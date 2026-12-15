// Copyright 2024-present the vsag project
// SPDX-License-Identifier: Apache-2.0

#include "sindi_tiered.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <nlohmann/json.hpp>
#include <unordered_set>

#include "algorithm/inner_index_parameter.h"
#include "common.h"
#include "index_feature_list.h"
#include "utils/util_functions.h"
#include "vsag/filter.h"

namespace vsag {
namespace {
struct TieredParameter final : InnerIndexParameter {
    tiered::Config config;
};

uint32_t
read_count(const JsonType& json, const char* key, uint32_t fallback) {
    if (!json.Contains(key)) {
        return fallback;
    }
    const auto value = json[key];
    CHECK_ARGUMENT(value.IsNumberUnsigned() || (value.IsNumberInteger() && value.GetInt() >= 0),
                   std::string(key) + " must be a non-negative integer");
    const auto n = value.GetUint64();
    CHECK_ARGUMENT(n <= std::numeric_limits<uint32_t>::max(), std::string(key) + " exceeds uint32");
    return static_cast<uint32_t>(n);
}

float
read_weight(const JsonType& json, const char* key, float fallback) {
    if (!json.Contains(key)) {
        return fallback;
    }
    CHECK_ARGUMENT(json[key].IsNumber(), std::string(key) + " must be numeric");
    auto weight = json[key].GetFloat();
    CHECK_ARGUMENT(std::isfinite(weight) && weight >= 0 && weight < 16, "invalid weight threshold");
    return weight;
}

void
check_row(const SparseVector& v, std::vector<uint32_t>& tmp, bool base) {
    if (v.len_ == 0) {
        return;
    }
    CHECK_ARGUMENT(v.ids_ != nullptr && v.vals_ != nullptr, "missing sparse IDs or weights");
    bool sorted = true;
    for (uint32_t i = 0; i < v.len_; ++i) {
        const auto w = v.vals_[i];
        CHECK_ARGUMENT(std::isfinite(w) && w >= 0, "expected non-negative finite weights");
        if (base) {
            CHECK_ARGUMENT(w <= 65535.0F / tiered::Term::SCALE,
                           "document weight exceeds fixed-point range");
        }
        if (i && v.ids_[i] <= v.ids_[i - 1]) {
            sorted = false;
        }
    }
    if (!sorted) {
        tmp.assign(v.ids_, v.ids_ + v.len_);
        std::sort(tmp.begin(), tmp.end());
        CHECK_ARGUMENT(std::adjacent_find(tmp.begin(), tmp.end()) == tmp.end(),
                       "duplicate sparse term");
    }
}
}  // namespace

ParamPtr
SindiTiered::CheckAndMappingExternalParam(const JsonType& json, const IndexCommonParam& common) {
    CHECK_ARGUMENT(common.data_type_ == DataTypes::DATA_TYPE_SPARSE &&
                       common.metric_ == MetricType::METRIC_TYPE_IP,
                   "sindi_tiered requires sparse inner product");
    CHECK_ARGUMENT(common.extra_info_size_ == 0, "extra info is unsupported");
    auto param = std::make_shared<TieredParameter>();
    auto& c = param->config;
    CHECK_ARGUMENT(json.IsObject() || json.GetInnerJson()->is_null(),
                   "expected index_param object");
    for (const auto& item : json.GetInnerJson()->items()) {
        const auto& key = item.key();
        CHECK_ARGUMENT(key == "window_size" || key == "head_size" || key == "middle_end" ||
                           key == "min_weight" || key == "tail_threshold",
                       "invalid config param: " + key);
    }
    c.window_size = read_count(json, "window_size", c.window_size);
    c.head_size = read_count(json, "head_size", c.head_size);
    c.middle_end = read_count(json, "middle_end", c.middle_end);
    c.min_weight = read_weight(json, "min_weight", c.min_weight);
    c.tail_threshold = read_weight(json, "tail_threshold", c.tail_threshold);
    CHECK_ARGUMENT(c.window_size == 4096 || c.window_size == 8192,
                   "window_size must be 4096 or 8192");
    CHECK_ARGUMENT(c.head_size > 0 && c.head_size < c.middle_end,
                   "require 0 < head_size < middle_end");
    CHECK_ARGUMENT(c.min_weight <= c.tail_threshold, "min_weight exceeds tail_threshold");
    return param;
}

SindiTiered::SindiTiered(const ParamPtr& param, const IndexCommonParam& common)
    : InnerIndexInterface(std::static_pointer_cast<TieredParameter>(param), common),
      config_(std::static_pointer_cast<TieredParameter>(param)->config) {
}

void
SindiTiered::InitFeatures() {
    index_feature_list_->SetFeature(IndexFeature::SUPPORT_EXPORT_IDS, false);
    index_feature_list_->SetFeatures({IndexFeature::SUPPORT_BUILD,
                                      IndexFeature::SUPPORT_KNN_SEARCH,
                                      IndexFeature::SUPPORT_KNN_SEARCH_WITH_ID_FILTER,
                                      IndexFeature::SUPPORT_SEARCH_CONCURRENT,
                                      IndexFeature::SUPPORT_METRIC_TYPE_INNER_PRODUCT});
}

std::vector<int64_t>
SindiTiered::Build(const DatasetPtr& base) {
    using tiered::Term;
    CHECK_ARGUMENT(labels_.empty(), "sindi_tiered supports a single build");
    CHECK_ARGUMENT(
        base && base->GetNumElements() > 0 && base->GetNumElements() <= tiered::Postings::MAX_ROWS,
        "expected 1 to 2^25 sparse documents");
    const auto n = static_cast<uint32_t>(base->GetNumElements());
    auto* vectors = base->GetSparseVectors();
    auto* ids = base->GetIds();
    CHECK_ARGUMENT(ids && vectors, "missing sparse documents or labels");
    std::vector<int64_t> labels(ids, ids + n);
    std::vector<std::vector<uint64_t>> buckets(Term::RADIX);
    {
        std::unordered_set<int64_t> seen;
        std::vector<uint32_t> tmp;
        for (uint32_t i = 0; i < n; ++i) {
            CHECK_ARGUMENT(seen.insert(ids[i]).second, "duplicate document label");
            const auto& doc = vectors[i];
            check_row(doc, tmp, true);
            for (uint32_t j = 0; j < doc.len_; ++j) {
                const auto w = doc.vals_[j];
                if (w < config_.min_weight || w * Term::SCALE < 0.5F) {
                    continue;
                }
                const auto term = doc.ids_[j];
                buckets[Term::Bucket(term)].push_back(Term::Pack(term, i, w));
            }
        }
    }
    std::vector<Term> terms;
    for (uint32_t b = 0; b < Term::RADIX; ++b) {
        Term::Unpack(b, buckets[b], terms);
    }
    std::sort(terms.begin(), terms.end(), [](const Term& x, const Term& y) { return x.id < y.id; });
    tiered::Postings index;
    if (config_.window_size == 8192) {
        index.Build<13>(terms, n, config_);
    } else {
        index.Build<12>(terms, n, config_);
    }
    postings_ = std::move(index);
    labels_ = std::move(labels);
    return {};
}

DatasetPtr
SindiTiered::KnnSearch(const DatasetPtr& query,
                       int64_t k,
                       const std::string& parameters,
                       const FilterPtr& filter,
                       Allocator* allocator) const {
    CHECK_ARGUMENT(k > 0 && query && query->GetNumElements() == 1 && query->GetSparseVectors(),
                   "expected a single sparse query and positive k");
    const auto& v = query->GetSparseVectors()[0];
    std::vector<uint32_t> tmp;
    check_row(v, tmp, false);
    const auto json = JsonType::Parse(parameters.empty() ? "{}" : parameters);
    CHECK_ARGUMENT(json.IsObject(), "expected a search object");
    const auto search = json.Contains(NAME) ? json[NAME] : json;
    CHECK_ARGUMENT(search.IsObject(), "expected sindi_tiered search object");
    for (const auto& item : search.GetInnerJson()->items()) {
        const auto& key = item.key();
        CHECK_ARGUMENT(key == "n_candidate" || key == "filter_callback_limit",
                       "invalid search param: " + key);
    }
    auto candidates = read_count(search, "n_candidate", 1800);
    CHECK_ARGUMENT(candidates > 0, "n_candidate must be positive");
    uint64_t limit = read_count(search, "filter_callback_limit", 0);
    if (!filter || limit == 0) {
        limit = std::numeric_limits<uint64_t>::max();
    }
    auto allow = [&](uint32_t row) { return !filter || filter->CheckValid(labels_[row]); };
    const auto count = static_cast<uint32_t>(std::min(k, GetNumElements()));
    tiered::Scratch work;
    if (count > 0) {
        if (config_.window_size == 8192) {
            postings_.Search<13>(v.ids_, v.vals_, v.len_, count, candidates, limit, allow, work);
        } else {
            postings_.Search<12>(v.ids_, v.vals_, v.len_, count, candidates, limit, allow, work);
        }
    }
    auto [result, distances, ids] = create_fast_dataset(static_cast<int64_t>(work.hits.size()),
                                                        allocator ? allocator : allocator_);
    for (uint64_t i = 0; i < work.hits.size(); ++i) {
        const auto& hit = work.hits[i];
        ids[i] = labels_[hit.row];
        distances[i] = 1.0F - hit.score;
    }
    return result;
}

std::vector<int64_t>
SindiTiered::Add(const DatasetPtr&) {
    throw VsagException(ErrorType::UNSUPPORTED_INDEX_OPERATION, "sindi_tiered is build-only");
}
DatasetPtr
SindiTiered::RangeSearch(
    const DatasetPtr&, float, const std::string&, const FilterPtr&, int64_t) const {
    throw VsagException(ErrorType::UNSUPPORTED_INDEX_OPERATION, "sindi_tiered supports k-NN only");
}
void
SindiTiered::Serialize(StreamWriter&) const {
    throw VsagException(ErrorType::UNSUPPORTED_INDEX_OPERATION, "sindi_tiered is in-memory only");
}
void
SindiTiered::Deserialize(StreamReader&) {
    throw VsagException(ErrorType::UNSUPPORTED_INDEX_OPERATION, "sindi_tiered is in-memory only");
}
}  // namespace vsag
