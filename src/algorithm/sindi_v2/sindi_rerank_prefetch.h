// Copyright 2024-present the vsag project
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <array>
#include <optional>
#include <utility>
#include <vector>

#include "datacell/sparse_read_execution.h"
#include "impl/searcher/search_execution_context.h"
#include "io/async_io/aio_context.h"
#include "sindi_v2_parallel_search.h"
#include "storage/parallel_deserialize_utils.h"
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
            auto* reads = resources != nullptr ? resources->reads.get() : &shared_pool();
            auto* pool = reads != nullptr ? reads->pool.get() : resources->pool.get();
            if (pool == nullptr || pool->RequiresInlineExecution()) {
                return false;
            }
            uint32_t wanted = 1;
#if HAVE_LIBAIO
            // Keep small batches intact and leave the caller available for refinement.
            if (resources != nullptr) {
                wanted = std::min<uint64_t>({maximum_workers,
                                             2,
                                             (count + IOContext::DEFAULT_REQUEST_COUNT - 1) /
                                                 IOContext::DEFAULT_REQUEST_COUNT});
            }
#endif
            if (reads != nullptr) {
                slots_ = reads->TryReserve(wanted);
                std::fill_n(pending_.begin(), slots_, reads);
            } else {
                reservation_.emplace(*resources);
                slots_ = reservation_->extra = resources->TryReserve(wanted);
            }
            if (slots_ == 0) {
                reservation_.reset();
                return false;
            }
            std::vector<typename Candidates::value_type> first(count);
            std::partial_sort_copy(shortlist.begin(), shortlist.end(), first.begin(), first.end());
            ids_.reserve(count);
            for (const auto& candidate : first) {
                ids_.push_back(candidate.second);
            }
            std::sort(ids_.begin(), ids_.end());
            distances_.resize(count);
            ready_.emplace(*pool, slots_);
            for (uint32_t slot = 0; slot < slots_; ++slot) {
                const auto first = count * slot / slots_;
                const auto length = count * (slot + 1) / slots_ - first;
                ready_->Submit([this, read, slot, first, length]() {
                    ActiveRead done(pending_[slot]);
                    QueryProfileTimer timer(
                        profile_ != nullptr && profile_->enabled ? &worker_ns_[slot] : nullptr);
                    SindiCpuTimer cpu_timer(profile_ != nullptr && profile_->profile_cpu,
                                            cpu_[slot]);
                    read(ids_.data() + first, distances_.data() + first, length);
                    scored_[slot] = length;
                });
                ++submitted_;
                if (profile_ != nullptr) {
                    profile_->prefetch_issued += length;
                }
            }
            return true;
        } catch (const std::exception&) {
            join();
            slots_ = 0;
            // Thread admission and buffer allocation are optional. The normal batch still runs.
            return false;
        }
    }

    // Read missing rows while prefetch is in flight, preserving finalist order.
    template <class Read>
    void
    Rerank(const InnerIdType* ids,
           float* output,
           uint64_t count,
           Read read,
           const SparseReadExecution* execution = nullptr) {
        if (slots_ == 0) {
            read(ids, output, count);
            return;
        }
        std::vector<uint32_t> cached(count, UINT32_MAX);
        for (uint32_t i = 0; i < count; ++i) {
            const auto it = std::lower_bound(ids_.begin(), ids_.end(), ids[i]);
            if (it != ids_.end() && *it == ids[i]) {
                cached[i] = static_cast<uint32_t>(it - ids_.begin());
            }
        }
        const auto read_missing = [&](bool retry_cached) {
            std::vector<InnerIdType> missing;
            missing.reserve(count);
            for (uint32_t i = 0; i < count; ++i) {
                if ((cached[i] != UINT32_MAX) == retry_cached) {
                    missing.push_back(ids[i]);
                }
            }
            if (missing.empty()) {
                return;
            }
            // Parallel foreground reads acquire their own caller slot. Hand off the CPU
            // reservation first, keeping single-batch and isolated reads overlapped.
            if (reservation_ && execution != nullptr &&
                CanParallelizeSparseReads(*execution, missing.size())) {
                join();
            }
            std::vector<float> scores(missing.size());
            read(missing.data(), scores.data(), missing.size());
            uint64_t next = 0;
            for (uint32_t i = 0; i < count; ++i) {
                if ((cached[i] != UINT32_MAX) == retry_cached) {
                    output[i] = scores[next++];
                }
            }
        };
        read_missing(false);
        if (!join()) {
            // A read for a discarded candidate must not fail the query. Retry required rows only.
            read_missing(true);
            return;
        }
        uint64_t reused = 0;
        for (uint32_t i = 0; i < count; ++i) {
            if (cached[i] != UINT32_MAX) {
                output[i] = distances_[cached[i]];
                ++reused;
            }
        }
        if (profile_ != nullptr) {
            profile_->prefetch_reused = reused;
        }
    }

    [[nodiscard]] uint32_t
    Slots() const {
        return slots_;
    }

    SearchExecutionReservation*
    Reservation() {
        return reservation_ ? &*reservation_ : nullptr;
    }

private:
    // Transfer one permit to the running worker. Unstarted slots remain with the caller.
    struct ActiveRead {
        explicit ActiveRead(SearchReadResources*& pending)
            : owner(std::exchange(pending, nullptr)) {
            if (owner != nullptr) {
                ++owner->running;
            }
        }
        ~ActiveRead() {
            if (owner != nullptr) {
                --owner->running;
                owner->Release(1);
            }
        }
        SearchReadResources* owner;
    };

    bool
    join() noexcept {
        if (ready_) {
            QueryProfileTimer timer(
                profile_ != nullptr && profile_->enabled ? &profile_->prefetch_wait_ns : nullptr);
            try {
                ready_->Run();
            } catch (...) {
                succeeded_ = false;
            }
            ready_.reset();
        }
        reservation_.reset();
        for (auto& pending : pending_) {
            if (pending != nullptr) {
                std::exchange(pending, nullptr)->Release(1);
            }
        }
        const auto submitted = std::exchange(submitted_, 0U);
        for (uint32_t slot = 0; slot < submitted; ++slot) {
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

    static SearchReadResources&
    shared_pool() {
        static SearchReadResources pool(4);
        return pool;
    }

    SindiV2SearchProfile* profile_;
    std::optional<SearchExecutionReservation> reservation_;
    std::array<SearchReadResources*, 2> pending_{};
    std::vector<InnerIdType> ids_;
    std::vector<float> distances_;
    std::optional<TaskBatch> ready_;
    std::array<SindiCpuTime, 2> cpu_{};
    std::array<uint64_t, 2> worker_ns_{};
    std::array<uint64_t, 2> scored_{};
    uint32_t slots_{0};
    uint32_t submitted_{0};
    bool succeeded_{true};
};
}  // namespace vsag
