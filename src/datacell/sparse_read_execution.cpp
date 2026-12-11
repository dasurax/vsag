// Copyright 2024-present the vsag project
// SPDX-License-Identifier: Apache-2.0

#include "sparse_read_execution.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <exception>
#include <future>
#include <vector>

#include "impl/searcher/search_execution_context.h"
#include "impl/searcher/sindi_cpu_timer.h"
#include "impl/thread_pool/task_batch.h"
#include "io/policy/libaio_batch_read.h"
#include "sparse_query_profile.h"
#if HAVE_LIBAIO
#include "io/async_io/aio_context.h"
#endif

namespace vsag {
bool
CanParallelizeSparseReads(const SparseReadExecution& execution, uint64_t count) {
    if (execution.requested <= 1 or count == 0) {
        return false;
    }
#if HAVE_LIBAIO
    if (count <= IOContext::DEFAULT_REQUEST_COUNT or execution.resources == nullptr) {
        return false;
    }
    const auto& pool =
        execution.resources->reads ? execution.resources->reads->pool : execution.resources->pool;
    return pool and not pool->RequiresInlineExecution();
#else
    return false;
#endif
}

namespace {
void
run_sparse_ranges(SparseReadExecution& execution,
                  uint64_t count,
                  const std::function<void(uint32_t, uint64_t, uint64_t)>& run_range,
                  const std::function<void(uint32_t)>& prepare,
                  bool is_read) {
    execution.granted = 1;
    auto* resources = execution.resources;
    auto* reads = is_read && resources != nullptr ? resources->reads.get() : nullptr;
    if (reads != nullptr) {
        execution.isolated = true;
        execution.io_workers = reads->workers;
    }
    const bool parallel = is_read
                              ? CanParallelizeSparseReads(execution, count)
                              : execution.requested > 1 && count > 1 && resources != nullptr &&
                                    resources->pool && !resources->pool->RequiresInlineExecution();
    if (!parallel) {
        if (prepare) {
            prepare(1);
        }
        execution.tasks = count != 0 ? 1U : 0U;
        if (count != 0) {
            uint64_t read_ns = 0;
            try {
                QueryProfileTimer timer(execution.profile_search ? &read_ns : nullptr);
                run_range(0, 0, count);
            } catch (...) {
                execution.read_sum_ns += read_ns;
                execution.read_max_ns = std::max(execution.read_max_ns, read_ns);
                if (reads != nullptr) {
                    ++reads->failures;
                }
                throw;
            }
            execution.read_sum_ns += read_ns;
            execution.read_max_ns = std::max(execution.read_max_ns, read_ns);
        }
        return;
    }
    uint32_t maximum = static_cast<uint32_t>(std::min<uint64_t>(execution.requested, count));
#if HAVE_LIBAIO
    const auto batches = count / IOContext::DEFAULT_REQUEST_COUNT +
                         static_cast<uint64_t>(count % IOContext::DEFAULT_REQUEST_COUNT != 0);
    if (is_read) {
        maximum = static_cast<uint32_t>(std::min<uint64_t>(execution.requested, batches));
    }
#endif
    std::optional<SearchExecutionReservation> cpu_reservation;
    std::optional<SearchReadReservation> io_reservation;
    uint32_t extra = 0;
    {
        QueryProfileTimer timer(execution.profile_search ? &execution.admission_ns : nullptr);
        if (reads != nullptr) {
            io_reservation.emplace(*reads, maximum - 1);
            extra = io_reservation->remaining.load();
            execution.denied_helpers += maximum - 1 - extra;
        } else {
            cpu_reservation.emplace(*resources, !execution.caller_reserved);
            cpu_reservation->extra = resources->TryReserve(maximum - 1);
            extra = cpu_reservation->extra;
        }
    }
    const auto slots = extra + 1;
    execution.granted = slots;
    execution.tasks = slots;
    if (prepare) {
        prepare(slots);
    }
    std::vector<uint64_t> read_times(slots, 0);
    std::vector<uint64_t> queue_times(execution.profile_search ? slots : 0, 0);
    std::vector<std::chrono::steady_clock::time_point> submitted(execution.profile_search ? slots
                                                                                          : 0);
    std::vector<SindiCpuTime> cpu(slots);
    std::atomic<bool> failed{false};
    const bool wide = ScopedLargeBatchRead::Enabled();
    const auto run = [&](uint32_t slot) {
        ScopedLargeBatchRead io_policy(wide);
        SearchExecutionWorkerCompletion completion(
            is_read && slot != 0 && cpu_reservation ? &*cpu_reservation : nullptr);
        SearchReadCompletion io_completion(slot != 0 and io_reservation ? &*io_reservation
                                                                        : nullptr);
        if (slot != 0 and execution.profile_search) {
            queue_times[slot] =
                static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                          std::chrono::steady_clock::now() - submitted[slot])
                                          .count());
        }
        SindiCpuTimer cpu_timer(execution.profile_cpu and slot != 0, cpu[slot]);
        try {
            if (failed.load(std::memory_order_relaxed)) {
                return;
            }
            const auto first =
                is_read ? (count / slots) * slot + std::min<uint64_t>(count % slots, slot)
                        : count * slot / slots;
            const auto end =
                is_read ? first + count / slots + static_cast<uint64_t>(slot < count % slots)
                        : count * (slot + 1) / slots;
            QueryProfileTimer timer(execution.profile_search ? &read_times[slot] : nullptr);
            run_range(slot, first, end - first);
        } catch (...) {
            failed.store(true, std::memory_order_relaxed);
            throw;
        }
    };
    const auto& pool = reads != nullptr ? reads->pool : resources->pool;
    TaskBatch tasks(*pool, slots - 1);
    std::exception_ptr failure;
    try {
        for (uint32_t slot = 1; slot < slots; ++slot) {
            if (execution.profile_search) {
                submitted[slot] = std::chrono::steady_clock::now();
            }
            tasks.Submit([&, slot] { run(slot); });
        }
        run(0);
    } catch (...) {
        failure = std::current_exception();
        failed.store(true, std::memory_order_relaxed);
    }
    {
        QueryProfileTimer timer(execution.profile_search ? &execution.wait_ns : nullptr);
        try {
            tasks.Run();
        } catch (...) {
            if (failure == nullptr) {
                failure = std::current_exception();
            }
        }
    }
    for (uint32_t slot = 0; slot < slots; ++slot) {
        execution.read_sum_ns += read_times[slot];
        execution.read_max_ns = std::max(execution.read_max_ns, read_times[slot]);
        if (execution.profile_search) {
            execution.queue_sum_ns += queue_times[slot];
            execution.queue_max_ns = std::max(execution.queue_max_ns, queue_times[slot]);
        }
        if (execution.profile_cpu and slot != 0) {
            execution.worker_cpu_available &= cpu[slot].available;
            execution.worker_cpu_ns += cpu[slot].nanoseconds;
        }
    }
    io_reservation.reset();
    if (failure != nullptr and reads != nullptr) {
        ++reads->failures;
    }
    if (failure != nullptr) {
        std::rethrow_exception(failure);
    }
}
}  // namespace

void
ReadSparseRanges(SparseReadExecution& execution,
                 uint64_t count,
                 const std::function<void(uint64_t, uint64_t)>& read) {
    run_sparse_ranges(
        execution,
        count,
        [&](uint32_t, uint64_t first, uint64_t length) { read(first, length); },
        {},
        true);
}

void
run_sparse_tasks(SparseReadExecution& execution,
                 uint64_t count,
                 const std::function<void(uint32_t, uint64_t, uint64_t)>& task,
                 const std::function<void(uint32_t)>& prepare) {
    run_sparse_ranges(execution, count, task, prepare, false);
}
}  // namespace vsag
