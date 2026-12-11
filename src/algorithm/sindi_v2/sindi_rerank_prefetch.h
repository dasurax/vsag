// Copyright 2024-present the vsag project
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <array>
#include <future>
#include <optional>
#include <semaphore>
#include <utility>
#include <vector>

#include "impl/searcher/search_execution_context.h"
#include "impl/thread_pool/default_thread_pool.h"
#include "io/async_io/aio_context.h"
#include "sindi_v2_parallel_search.h"
#include "typing.h"

namespace vsag {

// One speculative shortlist per search, optionally split across two admitted I/O workers.
// The caller joins every task before releasing query data, including after submission failure.
class SindiRerankPrefetch {
public:
    explicit SindiRerankPrefetch(SindiV2SearchProfile* profile = nullptr) noexcept
        : profile_(profile) {
    }

    ~SindiRerankPrefetch() {
        join();
        if (pool_ != nullptr) {
            pool_->slots.release();
        }
    }

    template <class Candidates, class Read>
    bool
    Start(const Candidates& shortlist,
          uint64_t budget,
          Read read,
          SearchExecutionContext* resources = nullptr,
          uint32_t maximum_workers = 1) {
        const auto count = std::min<uint64_t>(budget, shortlist.size());
        if (count == 0 || maximum_workers == 0) {
            return false;
        }
        try {
            if (resources != nullptr) {
                if (!resources->pool || resources->pool->RequiresInlineExecution()) {
                    return false;
                }
                reservation_.emplace(*resources);
                uint32_t wanted = 1;
#if HAVE_LIBAIO
                // Keep small batches intact and leave at least the calling thread for refinement.
                wanted = std::min<uint64_t>({maximum_workers,
                                             2,
                                             (count + IOContext::DEFAULT_REQUEST_COUNT - 1) /
                                                 IOContext::DEFAULT_REQUEST_COUNT});
#endif
                reservation_->extra = resources->TryReserve(wanted);
                if (reservation_->extra == 0) {
                    reservation_.reset();
                    return false;
                }
                slots_ = reservation_->extra;
            } else {
                auto& pool = shared_pool();
                if (!pool.slots.try_acquire()) {
                    return false;
                }
                pool_ = &pool;
                slots_ = 1;
            }
            std::vector<typename Candidates::value_type> first(count);
            std::partial_sort_copy(shortlist.begin(), shortlist.end(), first.begin(), first.end());
            ids_.reserve(count);
            for (const auto& candidate : first) {
                ids_.push_back(candidate.second);
            }
            std::sort(ids_.begin(), ids_.end());
            distances_.resize(count);
            for (uint32_t slot = 0; slot < slots_; ++slot) {
                const auto first = count * slot / slots_;
                const auto length = count * (slot + 1) / slots_ - first;
                auto task = [this, read, slot, first, length]() {
                    QueryProfileTimer timer(profile_ && profile_->enabled ? &worker_ns_[slot]
                                                                          : nullptr);
                    SindiCpuTimer cpu_timer(profile_ && profile_->profile_cpu, cpu_[slot]);
                    read(ids_.data() + first, distances_.data() + first, length);
                    scored_[slot] = length;
                };
                ready_[slot] = resources ? resources->pool->GeneralEnqueue(std::move(task))
                                         : pool_->workers.Enqueue(std::move(task));
                if (profile_) {
                    profile_->prefetch_issued += length;
                }
            }
            return true;
        } catch (const std::exception&) {
            join();
            slots_ = 0;
            reservation_.reset();
            // Thread admission and buffer allocation are optional. The normal batch still runs.
            if (pool_ != nullptr) {
                pool_->slots.release();
                pool_ = nullptr;
            }
            return false;
        }
    }

    // Keep final candidate order. Only the missing IDs need another read while the batch is in flight.
    template <class Read>
    void
    Rerank(const InnerIdType* ids, float* output, uint64_t count, Read read) {
        if (slots_ == 0) {
            read(ids, output, count);
            return;
        }
        std::vector<InnerIdType> missing;
        std::vector<uint32_t> positions;
        std::vector<std::pair<uint32_t, uint32_t>> reused;
        missing.reserve(count);
        positions.reserve(count);
        reused.reserve(std::min<uint64_t>(ids_.size(), count));
        for (uint32_t i = 0; i < count; ++i) {
            const auto it = std::lower_bound(ids_.begin(), ids_.end(), ids[i]);
            if (it != ids_.end() && *it == ids[i]) {
                reused.emplace_back(i, static_cast<uint32_t>(it - ids_.begin()));
            } else {
                missing.push_back(ids[i]);
                positions.push_back(i);
            }
        }
        const auto read_missing = [&] {
            if (missing.empty()) {
                return;
            }
            std::vector<float> scores(missing.size());
            read(missing.data(), scores.data(), missing.size());
            for (uint32_t i = 0; i < missing.size(); ++i) {
                output[positions[i]] = scores[i];
            }
        };
        read_missing();
        if (!join()) {
            // A read for a discarded candidate must not fail the query. Retry required rows only.
            missing.clear();
            positions.clear();
            for (const auto& match : reused) {
                positions.push_back(match.first);
                missing.push_back(ids[match.first]);
            }
            read_missing();
            return;
        }
        if (profile_ != nullptr) {
            profile_->prefetch_reused = reused.size();
        }
        for (const auto& [destination, source] : reused) {
            output[destination] = distances_[source];
        }
    }

    [[nodiscard]] uint32_t
    Slots() const {
        return slots_;
    }

private:
    bool
    join() noexcept {
        if (joined_ || (!ready_[0].valid() && !ready_[1].valid())) {
            return succeeded_;
        }
        joined_ = true;
        QueryProfileTimer timer(profile_ && profile_->enabled ? &profile_->prefetch_wait_ns
                                                              : nullptr);
        for (uint32_t slot = 0; slot < ready_.size(); ++slot) {
            if (!ready_[slot].valid()) {
                continue;
            }
            try {
                ready_[slot].get();
            } catch (...) {
                succeeded_ = false;
            }
            if (profile_ != nullptr) {
                if (profile_->profile_cpu) {
                    profile_->worker_cpu_ns += cpu_[slot].nanoseconds;
                    profile_->worker_cpu_available &= cpu_[slot].available;
                }
                profile_->prefetch_worker_ns =
                    std::max(profile_->prefetch_worker_ns, worker_ns_[slot]);
                profile_->prefetch_scored += scored_[slot];
            }
        }
        return succeeded_;
    }

    struct Pool {
        static constexpr uint32_t WORKERS = 4;
        std::counting_semaphore<WORKERS> slots{WORKERS};
        DefaultThreadPool workers{WORKERS};
    };

    static Pool&
    shared_pool() {
        static Pool pool;
        return pool;
    }

    SindiV2SearchProfile* profile_;
    Pool* pool_{nullptr};
    std::optional<SearchExecutionReservation> reservation_;
    std::vector<InnerIdType> ids_;
    std::vector<float> distances_;
    std::array<std::future<void>, 2> ready_;
    std::array<SindiCpuTime, 2> cpu_{};
    std::array<uint64_t, 2> worker_ns_{};
    std::array<uint64_t, 2> scored_{};
    uint32_t slots_{0};
    bool joined_{false};
    bool succeeded_{true};
};
}  // namespace vsag
