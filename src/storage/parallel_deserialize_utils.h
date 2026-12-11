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

#include <fmt/format.h>

#include <algorithm>
#include <cstdint>
#include <functional>
#include <istream>
#include <vector>

#include "impl/thread_pool/task_batch.h"
#include "vsag/deserialize_reader.h"
#include "vsag_exception.h"

namespace vsag {

/// Building blocks for restoring a chunked index body concurrently: moving
/// frame bytes into pre-allocated io extents and propagating the first task
/// failure out of the pool. They carry no index-format knowledge, which is
/// why they live here in src/storage/ rather than beside an algorithm;
/// HGraph's parallel restore (hgraph_parallel_deserialize.cpp) is the only
/// consumer today.
///
/// Allocation contract: consume_chunk_stream and fill_extent_from_reader each
/// allocate one staging buffer per call, bounded by
/// PARALLEL_DESERIALIZE_SCRATCH_SIZE. That suits the intended usage of one call
/// per pool task, where the allocation is amortized against the frame I/O. A
/// caller that needs them in a tighter loop should add an overload taking a
/// caller-owned buffer rather than pay the repeated allocation.

/// Staging buffer size for moving io data bytes into the pre-allocated extents.
///
/// This is the request granularity, not just an allocation size: a task issues
/// ceil(bytes / this) Read calls and the same number of WriteRaw calls, and one
/// buffer of min(bytes, this) is allocated per call. So the value trades three
/// things off.
///
/// Round-trip count wants it large. A DeserializeReader may be network backed,
/// where every Read is a round trip; at 4 MiB a default 128 MiB chunk costs 32
/// of them, at 64 KiB it would cost 2048.
///
/// Concurrent footprint wants it small. Peak staging memory is (threads running
/// a fill task) * min(bytes, this), which is what rules out simply using the
/// chunk size: 32 threads * 128 MiB would stage 4 GiB.
///
/// Cache residency also wants it small, and loses. The buffer is written once
/// by Read and read once by WriteRaw with no reuse, so keeping it inside L2
/// would make that hop cheaper; 4 MiB does not, it goes through L3 or memory.
/// That is a deliberate choice: for the components this path exists for the
/// round-trip count dominates a per-byte cache hop.
constexpr uint64_t PARALLEL_DESERIALIZE_SCRATCH_SIZE = 4ULL * 1024 * 1024;

/// writes raw io bytes as (data, size, offset), type-erased over the component
using WriteRawFunc = std::function<void(const uint8_t*, uint64_t, uint64_t)>;

/// Consume one decompressed chunk stream into [io_offset, io_offset + logical).
/// The byte count must match exactly: with the skip-zeroing reserve a short
/// stream would leave uninitialized bytes and an over-long stream would write
/// past the pre-allocated extent.
inline void
consume_chunk_stream(std::istream& is,
                     const WriteRawFunc& write_raw,
                     uint64_t io_offset,
                     uint64_t logical) {
    std::vector<char> scratch(std::min(logical, PARALLEL_DESERIALIZE_SCRATCH_SIZE));
    uint64_t written = 0;
    while (written < logical) {
        const auto want = std::min<uint64_t>(scratch.size(), logical - written);
        is.read(scratch.data(), static_cast<std::streamsize>(want));
        const auto got = static_cast<uint64_t>(is.gcount());
        if (got == 0) {
            throw VsagException(
                ErrorType::INVALID_BINARY,
                fmt::format("decompressed chunk ends early: {} of {} bytes", written, logical));
        }
        write_raw(reinterpret_cast<const uint8_t*>(scratch.data()), got, io_offset + written);
        written += got;
    }
    char probe = 0;
    is.read(&probe, 1);
    if (is.gcount() != 0) {
        throw VsagException(ErrorType::INVALID_BINARY,
                            fmt::format("decompressed chunk longer than {} bytes", logical));
    }
}

/// Fill [io_offset, io_offset + size) with plain bytes read from
/// [file_offset, file_offset + size).
inline void
fill_extent_from_reader(DeserializeReader& reader,
                        const WriteRawFunc& write_raw,
                        uint64_t file_offset,
                        uint64_t io_offset,
                        uint64_t size) {
    std::vector<char> scratch(std::min(size, PARALLEL_DESERIALIZE_SCRATCH_SIZE));
    uint64_t pos = 0;
    while (pos < size) {
        const auto step = std::min<uint64_t>(scratch.size(), size - pos);
        reader.Read(file_offset + pos, step, scratch.data());
        write_raw(reinterpret_cast<const uint8_t*>(scratch.data()), step, io_offset + pos);
        pos += step;
    }
}

/// Invoke reader.ReadDecompressed while guaranteeing that the parallel
/// pipeline only surfaces VsagException. The public DeserializeReader
/// interface defaults ReadDecompressed to throw std::runtime_error (the
/// public header cannot depend on internal exception types), so a plain
/// reader handed a compressed body would otherwise leak that type through
/// the task error propagation and force callers of ParallelDeserialize to
/// catch two exception families for one failure path.
inline void
read_decompressed_checked(DeserializeReader& reader,
                          uint64_t offset,
                          uint64_t compressed_size,
                          const std::function<void(std::istream&)>& consume) {
    try {
        reader.ReadDecompressed(offset, compressed_size, consume);
    } catch (const VsagException&) {
        throw;
    } catch (const std::exception& e) {
        throw VsagException(
            ErrorType::INTERNAL_ERROR,
            fmt::format("ReadDecompressed failed at offset {} ({} compressed bytes): {}",
                        offset,
                        compressed_size,
                        e.what()));
    }
}

}  // namespace vsag
