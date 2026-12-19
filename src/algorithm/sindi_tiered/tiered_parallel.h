// Copyright 2024-present the vsag project
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <exception>
#include <future>
#include <numeric>
#include <optional>
#include <vector>

#include "impl/searcher/search_execution_context.h"
#include "impl/searcher/sindi_cpu_timer.h"

namespace vsag::tiered {
struct Hit {
    float score;
    uint32_t row;

    bool
    operator<(const Hit& other) const {
        return score > other.score || (score == other.score && row < other.row);
    }
};

struct Cursor {
    const uint32_t* next;
    const uint32_t* end;
    float scale;
};

struct Run {
    const uint16_t* next;
    const uint16_t* lengths;
    float scale;
    float bias;
};

struct WindowCursors {
    std::vector<Cursor> heads;
    std::vector<Run> runs;

    // The stored head is row-sorted. Middle runs already have a length per window.
    void
    Advance(uint32_t first, uint32_t past, uint32_t shift) {
        const uint64_t boundary = uint64_t(past) << shift;
        for (auto& head : heads) {
            head.next = std::lower_bound(head.next, head.end, boundary);
        }
        for (auto& run : runs) {
            run.next += std::accumulate(run.lengths + first, run.lengths + past, uint32_t{0});
        }
    }
};

struct WindowExecution {
    SearchExecutionContext* resources{nullptr};
    uint32_t requested{1};
    uint32_t granted{1};
    uint32_t batches{0};
    bool profile_cpu{false};
    SindiCpuTime helpers{0, true};
};

struct WindowSlice {
    WindowCursors cursors;
    uint32_t first{0};
    uint32_t past{0};
    std::vector<Hit> pending;
    SindiCpuTime cpu;
};

// Slots accumulate disjoint contiguous ranges. Only the caller may consult the
// user filter or update the shortlist, in the same order as a serial scan.
template <typename Scan, typename Consume>
void
scan_ordered(WindowExecution& exec,
             WindowCursors& cursor,
             uint32_t windows,
             uint32_t shift,
             const float& cutoff,
             Scan scan,
             Consume consume) {
    constexpr uint32_t min_windows = 32;
    constexpr uint32_t batch_windows = 1024;
    constexpr uint32_t seed = 16;
    auto serial = [&](WindowCursors& c, uint32_t first, uint32_t past) {
        return scan(c, first, past, cutoff, consume, nullptr);
    };
    auto* resources = exec.resources;
    if (exec.requested == 1 || windows < seed + 2 * min_windows || !resources || !resources->pool ||
        resources->pool->RequiresInlineExecution()) {
        serial(cursor, 0, windows);
        return;
    }

    if (!serial(cursor, 0, seed)) {
        return;
    }
    std::vector<WindowSlice> slices;
    std::vector<std::future<void>> jobs;
    for (uint32_t base = seed; base < windows;) {
        const uint32_t count = std::min(batch_windows, windows - base);
        const uint32_t wanted = std::min(exec.requested, count / min_windows);
        if (wanted < 2) {
            serial(cursor, base, windows);
            return;
        }

        std::optional<SearchExecutionReservation> reservation(std::in_place, *resources);
        const auto extra = resources->TryReserve(wanted - 1);
        reservation->extra = extra;
        if (extra == 0) {
            serial(cursor, base, windows);
            return;
        }
        const auto width = extra + 1;
        exec.granted = std::max(exec.granted, width);
        ++exec.batches;
        slices.resize(width);
        jobs.clear();
        jobs.reserve(extra);
        for (uint32_t i = 0; i < width; ++i) {
            auto& slice = slices[i];
            slice.first = base + count * i / width;
            slice.past = base + count * (i + 1) / width;
            slice.cursors = cursor;
            slice.pending.clear();
            if (slice.past < windows) {
                cursor.Advance(slice.first, slice.past, shift);
            }
        }

        // Monotone lower bound. A stale bound only stages more hits. Equal scores
        // must survive for the serial tie break and callback budget.
        const float floor = cutoff;
        std::atomic<bool> cancelled{false};
        std::exception_ptr failure;
        bool more = true;
        try {
            for (uint32_t i = 1; i < width; ++i) {
                jobs.emplace_back(resources->pool->GeneralEnqueue([&, i] {
                    SearchExecutionWorkerCompletion completion(&*reservation);
                    auto& slice = slices[i];
                    SindiCpuTimer cpu(exec.profile_cpu, slice.cpu);
                    auto stage = [&](Hit hit) {
                        slice.pending.push_back(hit);
                        return true;
                    };
                    // Pause only on a window boundary. The caller resumes the
                    // unscored suffix directly, even for an all-ties query.
                    while (slice.first < slice.past && slice.pending.size() < 32768) {
                        if (!scan(slice.cursors,
                                  slice.first,
                                  slice.first + 1,
                                  floor,
                                  stage,
                                  &cancelled)) {
                            break;
                        }
                        ++slice.first;
                    }
                }));
            }
            more = serial(slices[0].cursors, base, slices[0].past);
        } catch (...) {
            failure = std::current_exception();
            more = false;
        }
        cancelled.store(!more, std::memory_order_relaxed);
        for (auto& job : jobs) {
            try {
                job.get();
            } catch (...) {
                cancelled.store(true, std::memory_order_relaxed);
                if (!failure) {
                    failure = std::current_exception();
                }
            }
        }
        reservation.reset();
        if (failure) {
            std::rethrow_exception(failure);
        }
        for (uint32_t i = 1; i < width; ++i) {
            auto& slice = slices[i];
            if (exec.profile_cpu) {
                exec.helpers.available &= slice.cpu.available;
                exec.helpers.nanoseconds += slice.cpu.nanoseconds;
            }
        }
        if (!more) {
            return;
        }
        for (uint32_t i = 1; i < width; ++i) {
            auto& slice = slices[i];
            for (const auto& hit : slice.pending) {
                if (hit.score >= cutoff && !consume(hit)) {
                    return;
                }
            }
            if (slice.first < slice.past && !serial(slice.cursors, slice.first, slice.past)) {
                return;
            }
        }
        base += count;
    }
}
}  // namespace vsag::tiered
