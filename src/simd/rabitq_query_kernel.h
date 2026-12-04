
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

namespace vsag::simd {

// Pyramid routing can move a request to a worker thread. Scope the kernel selection
// at both entry points and restore the caller's selection on return or exception.
class ScopedRaBitQQueryKernel {
public:
    explicit ScopedRaBitQQueryKernel(bool enabled) : previous_(current_) {
        current_ = enabled;
    }
    ~ScopedRaBitQQueryKernel() {
        current_ = previous_;
    }
    ScopedRaBitQQueryKernel(const ScopedRaBitQQueryKernel&) = delete;
    ScopedRaBitQQueryKernel&
    operator=(const ScopedRaBitQQueryKernel&) = delete;

    [[nodiscard]] static bool
    Enabled() {
        return current_;
    }

private:
    inline static thread_local bool current_{false};
    bool previous_;
};

}  // namespace vsag::simd
