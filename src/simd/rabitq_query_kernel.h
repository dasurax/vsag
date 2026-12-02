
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
class ScopedThreeBitQueryKernel {
public:
    explicit ScopedThreeBitQueryKernel(bool enabled) : previous_(enabled_) {
        enabled_ = enabled;
    }
    ~ScopedThreeBitQueryKernel() {
        enabled_ = previous_;
    }
    ScopedThreeBitQueryKernel(const ScopedThreeBitQueryKernel&) = delete;
    ScopedThreeBitQueryKernel&
    operator=(const ScopedThreeBitQueryKernel&) = delete;

    [[nodiscard]] static bool
    Enabled() {
        return enabled_;
    }

private:
    inline static thread_local bool enabled_{false};
    bool previous_;
};

}  // namespace vsag::simd
