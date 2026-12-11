// Copyright 2024-present the vsag project
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <exception>
#include <future>
#include <mutex>
#include <utility>
#include <vector>

#include "impl/logger/logger.h"
#include "vsag/thread_pool.h"

namespace vsag {

/// Wait for all tasks; the first exception wins, the rest are drained so no
/// task outlives the stack frames it references.
inline void
join_all(std::vector<std::future<void>>& futures) {
    std::exception_ptr first = nullptr;
    for (auto& future : futures) {
        try {
            future.get();
        } catch (...) {
            if (first == nullptr) {
                first = std::current_exception();
            }
        }
    }
    if (first != nullptr) {
        std::rethrow_exception(first);
    }
}

/// Thread pools are not required to propagate task exceptions through the
/// returned futures (SafeThreadPool logs and swallows them), so every task
/// records its failure here and the orchestrator rethrows after the join.
/// TaskBatch owns one of these and does the recording, so callers normally use
/// TaskBatch rather than this class directly.
class FirstTaskError {
public:
    void
    Capture() {
        std::lock_guard<std::mutex> lock(mutex_);
        if (error_ == nullptr) {
            error_ = std::current_exception();
        }
    }

    void
    RethrowIfAny() {
        // uncontended after the join; keeps the read correct even for
        // ThreadPool implementations whose futures synchronize loosely
        std::lock_guard<std::mutex> lock(mutex_);
        if (error_ != nullptr) {
            std::rethrow_exception(error_);
        }
    }

    [[nodiscard]] bool
    HasError() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return error_ != nullptr;
    }

private:
    mutable std::mutex mutex_;
    std::exception_ptr error_{nullptr};
};

/// One round of "fan tasks out, wait, surface the first failure".
///
/// Submit wraps every task body, so a task cannot lose its exception in a pool
/// that swallows them; that contract is structural here rather than something
/// each call site has to remember. Tasks capture references into the caller's
/// stack frame, so the batch drains in its destructor too: if building a task
/// throws midway, the already running ones are still joined before the frame
/// they point at unwinds.
///
/// Run() is the normal exit and must be called before destruction. If it was
/// not (a bug at the call site, or an early return between Submit and Run),
/// the destructor still joins the tasks and then rethrows the first recorded
/// failure, so a task exception is never silently dropped; the rethrow is
/// suppressed while the stack is already unwinding, where a second in-flight
/// exception would terminate.
class TaskBatch {
public:
    /// expected_tasks must be the exact task count: the reservation keeps
    /// Submit from reallocating, which would otherwise be able to throw while
    /// tasks are already running.
    TaskBatch(ThreadPool& pool, size_t expected_tasks) : pool_(pool) {
        futures_.reserve(expected_tasks);
    }

    ~TaskBatch() noexcept(false) {
        try {
            join_all(futures_);
        } catch (...) {
            // Also preserve failures originating in the pool's future, outside the task wrapper.
            error_.Capture();
        }
        if (!ran_ && std::uncaught_exceptions() == 0) {
            error_.RethrowIfAny();
        } else if (!ran_ && error_.HasError()) {
            // an exception is already in flight, so rethrowing here would
            // call std::terminate; make the suppressed failure at least
            // visible instead of losing it without a trace
            logger::warn(
                "TaskBatch destroyed during stack unwinding with a recorded task failure; "
                "the failure is suppressed in favor of the in-flight exception");
        }
    }

    TaskBatch(const TaskBatch&) = delete;
    TaskBatch&
    operator=(const TaskBatch&) = delete;

    template <class Fn>
    void
    Submit(Fn&& task) {
        futures_.push_back(pool_.Enqueue([this, task = std::forward<Fn>(task)]() {
            try {
                task();
            } catch (...) {
                error_.Capture();
            }
        }));
    }

    /// Join every task, then rethrow the first failure any of them hit.
    void
    Run() {
        ran_ = true;
        // join_all consumes the futures even when it rethrows, so move them
        // out first: the destructor must not wait on them a second time
        std::vector<std::future<void>> pending;
        pending.swap(futures_);
        join_all(pending);
        error_.RethrowIfAny();
    }

private:
    ThreadPool& pool_;
    // std::vector rather than the allocator-aware Vector on purpose, same as
    // the scratch buffers above: futures are move-only task machinery, not
    // index data, the count is bounded by the task fan-out, and TaskBatch has
    // no handle to an index allocator.
    std::vector<std::future<void>> futures_;
    FirstTaskError error_;
    bool ran_{false};
};

}  // namespace vsag
