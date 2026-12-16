// Copyright 2024-present the vsag project
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "io/async_io/async_io.h"
#include "quantization/sparse_quantization/sparse_quantizer.h"
#include "tiered_postings.h"

namespace vsag::tiered {

// One 32-bit word per row. SparseQuantizer pads both formats to four bytes.
// Store the row of each wrap so even a >16 GiB payload needs no reverse label map.
class RowOffsets {
    friend struct Snapshot;

public:
    void
    Reserve(uint64_t rows) {
        words_.reserve(rows + 1);
        words_.push_back(0);
    }

    void
    Append(uint64_t end) {
        if ((end >> 34) > wraps_.size()) {
            wraps_.push_back(static_cast<uint32_t>(words_.size()));
        }
        words_.push_back(static_cast<uint32_t>(end >> 2));
    }

    [[nodiscard]] uint64_t
    At(uint32_t i) const {
        const uint64_t upper = std::upper_bound(wraps_.begin(), wraps_.end(), i) - wraps_.begin();
        return (upper << 34) | (uint64_t(words_[i]) << 2);
    }

    [[nodiscard]] uint64_t
    Bytes() const {
        return (words_.capacity() + wraps_.capacity()) * sizeof(uint32_t);
    }

private:
    std::vector<uint32_t> words_;
    std::vector<uint32_t> wraps_;
};

// Reserve the caller's scratch name exclusively. An existing file is never
// truncated, and failed builds release their scratch file as well.
class Backing {
public:
    explicit Backing(const std::string& path) : path_(std::filesystem::absolute(path)) {
        int fd = ::open(path_.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
        if (fd < 0) {
            throw VsagException(ErrorType::INVALID_ARGUMENT,
                                "rerank_io.file_path must be a new writable file");
        }
        struct stat file{};
        const bool ok = ::fstat(fd, &file) == 0;
        ::close(fd);
        if (!ok) {
            throw VsagException(ErrorType::INTERNAL_ERROR, "cannot identify rerank file");
        }
        device_ = file.st_dev;
        inode_ = file.st_ino;
    }
    ~Backing() {
        struct stat file{};
        if (::lstat(path_.c_str(), &file) == 0 && file.st_dev == device_ && file.st_ino == inode_) {
            (void)::unlink(path_.c_str());
        }
    }
    Backing(const Backing&) = delete;
    Backing&
    operator=(const Backing&) = delete;

private:
    std::filesystem::path path_;
    dev_t device_;
    ino_t inode_;
};

class Reranker {
    friend struct Snapshot;

public:
    Reranker(const std::string& path, bool fp16, const IndexCommonParam& common)
        : backing_(path), io_(path, common.allocator_.get()) {
        auto param = std::make_shared<SparseQuantizerParameter>();
        if (fp16) {
            param->value_type = SparseQuantizerValueType::FP16;
        }
        quantizer_ = std::make_shared<SparseQuantizer<>>(param, common);
    }

    void
    Build(const SparseVector* vectors, uint64_t rows) {
        offsets_.Reserve(rows);
        // AsyncIO synchronizes each write. Pack multiple rows into a write.
        constexpr uint64_t batch = 8ULL << 20;
        std::vector<uint8_t> buf;
        buf.reserve(batch);
        for (uint64_t i = 0; i < rows; ++i) {
            const auto& v = vectors[i];
            const auto len = quantizer_->GetCodeSizeByLength(v.len_);
            if (len > UINT32_MAX) {
                throw std::invalid_argument("sparse rerank row is too long");
            }
            if (!buf.empty() && buf.size() + len > batch) {
                io_.Write(buf.data(), buf.size(), bytes_ - buf.size());
                buf.clear();
            }
            const auto pos = buf.size();
            buf.resize(pos + len);
            if (!quantizer_->EncodeOneImpl(reinterpret_cast<const float*>(&v), buf.data() + pos)) {
                throw std::runtime_error("sparse vector encoding failed");
            }
            bytes_ += len;
            offsets_.Append(bytes_);
        }
        if (!buf.empty()) {
            io_.Write(buf.data(), buf.size(), bytes_ - buf.size());
        }
    }

    void
    Rank(const SparseVector& query,
         std::vector<Hit>& hits,
         uint32_t k,
         const std::vector<int64_t>& labels,
         Scratch& work) const {
        if (hits.empty()) {
            return;
        }
        auto computer = quantizer_->FactoryComputer();
        computer->SetQuery(reinterpret_cast<const float*>(&query));
        constexpr uint32_t batch = 256;
        std::vector<uint8_t> codes;
        std::array<uint64_t, batch> starts;
        std::array<uint64_t, batch> sizes;
        for (uint64_t i = 0; i < hits.size(); i += batch) {
            work.CheckDeadline();
            const auto n = std::min<uint64_t>(batch, hits.size() - i);
            uint64_t bytes = 0;
            for (uint32_t j = 0; j < n; ++j) {
                const auto row = hits[i + j].row;
                starts[j] = offsets_.At(row);
                sizes[j] = offsets_.At(row + 1) - starts[j];
                bytes += sizes[j];
            }
            codes.resize(bytes);
            if (!io_.MultiRead(codes.data(), sizes.data(), starts.data(), n)) {
                throw std::runtime_error("rerank batch read failed");
            }
            auto* p = codes.data();
            for (uint32_t j = 0; j < n; ++j) {
                uint32_t count = 0;
                std::memcpy(&count, p, sizeof(count));
                if (quantizer_->GetCodeSizeByLength(count) != sizes[j]) {
                    throw std::runtime_error("invalid rerank row size");
                }
                float distance;
                computer->ComputeDist(p, &distance);
                hits[i + j].score = -distance;
                p += sizes[j];
            }
        }
        const auto count = std::min<uint64_t>(k, hits.size());
        std::partial_sort(hits.begin(),
                          hits.begin() + static_cast<int64_t>(count),
                          hits.end(),
                          [&](const Hit& a, const Hit& b) {
                              if (a.score == b.score) {
                                  return labels[a.row] < labels[b.row];
                              }
                              return a.score > b.score;
                          });
        hits.resize(count);
    }

    [[nodiscard]] uint64_t
    Bytes() const {
        // PosixFileBackend reports logical file bytes, accounted separately below.
        return offsets_.Bytes() + sizeof(Reranker) + sizeof(SparseQuantizer<>);
    }
    [[nodiscard]] uint64_t
    DiskBytes() const {
        return bytes_;
    }

private:
    Backing backing_;
    AsyncIO io_;
    std::shared_ptr<SparseQuantizer<>> quantizer_;
    RowOffsets offsets_;
    uint64_t bytes_{0};
};

}  // namespace vsag::tiered
