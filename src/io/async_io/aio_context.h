
// Copyright 2024-present the vsag project
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

#if HAVE_LIBAIO

#include <vector>

#include "libaio.h"
#include "utils/resource_object.h"
#include "utils/resource_object_pool.h"
#include "vsag_exception.h"

namespace vsag {

/**
 * @brief Linux libaio context for asynchronous IO operations.
 *
 * This class manages the io_context_t and associated control blocks (iocb)
 * for performing asynchronous read/write operations using the Linux AIO subsystem.
 * It is pooled via IOContextPool for efficient reuse across AsyncIO instances.
 */
class IOContext : public ResourceObject {
public:
    static constexpr uint32_t DEFAULT_REQUEST_COUNT = 100;
    static constexpr uint32_t LARGE_REQUEST_COUNT = 256;

    explicit IOContext(uint32_t capacity = DEFAULT_REQUEST_COUNT)
        : cb_(capacity), events_(capacity), storage_(capacity) {
        int result = io_setup(static_cast<int>(capacity), &ctx_);
        if (result != 0 && capacity > DEFAULT_REQUEST_COUNT) {
            // A busy host can reach the kernel AIO event limit. Keep the usual batch size available.
            result = io_setup(DEFAULT_REQUEST_COUNT, &ctx_);
            events_.resize(DEFAULT_REQUEST_COUNT);
        }
        if (result != 0) {
            throw VsagException(ErrorType::INTERNAL_ERROR,
                                "io_setup failed with result " + std::to_string(result));
        }
        for (uint32_t i = 0; i < capacity; ++i) {
            cb_[i] = &storage_[i];
        }
    }

    ~IOContext() override {
        if (ctx_ != nullptr) {
            io_destroy(ctx_);
        }
    }

    void
    Reset() override {
    }

    [[nodiscard]] uint32_t
    Capacity() const {
        return static_cast<uint32_t>(events_.size());
    }

    [[nodiscard]] uint64_t
    GetMemoryUsage() const override {
        return sizeof(IOContext) + cb_.capacity() * sizeof(iocb*) +
               events_.capacity() * sizeof(io_event) + storage_.capacity() * sizeof(iocb);
    }

    io_context_t ctx_{nullptr};
    std::vector<iocb*> cb_;
    std::vector<io_event> events_;

private:
    std::vector<iocb> storage_;
};

/// Pool type for managing reusable IOContext objects.
using IOContextPool = ResourceObjectPool<IOContext>;

}  // namespace vsag

#endif  // HAVE_LIBAIO
