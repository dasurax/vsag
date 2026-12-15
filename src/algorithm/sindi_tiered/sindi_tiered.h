// Copyright 2024-present the vsag project
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "algorithm/inner_index_interface.h"
#include "index_common_param.h"
#include "tiered_postings.h"

namespace vsag {

// Experimental build-once sparse IP index. The existing SINDI layouts and
// search parameters remain separate.
class SindiTiered final : public InnerIndexInterface {
public:
    static constexpr const char* NAME = "sindi_tiered";

    static ParamPtr
    CheckAndMappingExternalParam(const JsonType& json, const IndexCommonParam& common);

    SindiTiered(const ParamPtr& param, const IndexCommonParam& common);

    std::string
    GetName() const override {
        return NAME;
    }
    IndexType
    GetIndexType() const override {
        return IndexType::SPARSE;
    }
    int64_t
    GetNumElements() const override {
        return static_cast<int64_t>(labels_.size());
    }
    uint64_t
    GetMemoryUsage() const override {
        return postings_.Bytes() + labels_.capacity() * sizeof(int64_t);
    }
    void
    InitFeatures() override;
    std::vector<int64_t>
    Build(const DatasetPtr& base) override;
    std::vector<int64_t>
    Add(const DatasetPtr&) override;
    using InnerIndexInterface::KnnSearch;
    DatasetPtr
    KnnSearch(const DatasetPtr& query,
              int64_t k,
              const std::string& parameters,
              const FilterPtr& filter) const override {
        return KnnSearch(query, k, parameters, filter, allocator_);
    }
    DatasetPtr
    KnnSearch(const DatasetPtr& query,
              int64_t k,
              const std::string& parameters,
              const FilterPtr& filter,
              Allocator* allocator) const override;
    using InnerIndexInterface::RangeSearch;
    DatasetPtr
    RangeSearch(
        const DatasetPtr&, float, const std::string&, const FilterPtr&, int64_t) const override;
    using InnerIndexInterface::Deserialize;
    using InnerIndexInterface::Serialize;
    void
    Serialize(StreamWriter&) const override;
    void
    Deserialize(StreamReader&) override;

private:
    tiered::Config config_;
    tiered::Postings postings_;
    std::vector<int64_t> labels_;
};
}  // namespace vsag
