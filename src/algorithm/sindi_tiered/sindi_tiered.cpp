// Copyright 2024-present the vsag project
// SPDX-License-Identifier: Apache-2.0

#include "sindi_tiered.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <future>
#include <limits>
#include <nlohmann/json.hpp>
#include <string_view>
#include <unordered_set>

#include "algorithm/inner_index_parameter.h"
#include "common.h"
#include "index_feature_list.h"
#include "tiered_snapshot.h"
#include "utils/sparse_vector_transform.h"
#include "utils/util_functions.h"
#include "vsag/filter.h"

namespace vsag {
namespace {
void
require_argument(bool valid, std::string_view message) {
    CHECK_ARGUMENT(valid, std::string(message));
}

struct TieredParameter final : InnerIndexParameter {
    tiered::Config config;
    std::string path;
    bool fp16{true};
};

uint32_t
read_count(const JsonType& json, const char* key, uint32_t fallback) {
    if (!json.Contains(key)) {
        return fallback;
    }
    const auto value = json[key];
    require_argument(value.IsNumberUnsigned() ||
                         (value.IsNumberInteger() && value.GetInnerJson()->get<int64_t>() >= 0),
                     std::string(key) + " must be a non-negative integer");
    const auto n = value.GetUint64();
    require_argument(n <= std::numeric_limits<uint32_t>::max(),
                     std::string(key) + " exceeds uint32");
    return static_cast<uint32_t>(n);
}

float
read_weight(const JsonType& json, const char* key, float fallback) {
    if (!json.Contains(key)) {
        return fallback;
    }
    require_argument(json[key].IsNumber(), std::string(key) + " must be numeric");
    auto weight = json[key].GetFloat();
    require_argument(std::isfinite(weight) && weight >= 0 && weight < 16,
                     "invalid weight threshold");
    return weight;
}

void
check_row(const SparseVector& v, std::vector<uint32_t>& tmp, float max_weight) {
    if (v.len_ == 0) {
        return;
    }
    require_argument(v.ids_ != nullptr && v.vals_ != nullptr, "missing sparse IDs or weights");
    bool sorted = true;
    for (uint32_t i = 0; i < v.len_; ++i) {
        const auto w = v.vals_[i];
        require_argument(std::isfinite(w) && w >= 0, "expected non-negative finite weights");
        require_argument(w <= max_weight, "weight exceeds encoding range");
        if (i != 0 && v.ids_[i] <= v.ids_[i - 1]) {
            sorted = false;
        }
    }
    if (!sorted) {
        tmp.assign(v.ids_, v.ids_ + v.len_);
        std::sort(tmp.begin(), tmp.end());
        require_argument(std::adjacent_find(tmp.begin(), tmp.end()) == tmp.end(),
                         "duplicate sparse term");
    }
}
}  // namespace

ParamPtr
SindiTiered::CheckAndMappingExternalParam(const JsonType& json, const IndexCommonParam& common) {
    require_argument(common.data_type_ == DataTypes::DATA_TYPE_SPARSE &&
                         common.metric_ == MetricType::METRIC_TYPE_IP,
                     "sindi_tiered requires sparse inner product");
    require_argument(common.extra_info_size_ == 0, "extra info is unsupported");
    auto param = std::make_shared<TieredParameter>();
    auto& c = param->config;
    require_argument(json.IsObject() || json.GetInnerJson()->is_null(),
                     "expected index_param object");
    for (const auto& item : json.GetInnerJson()->items()) {
        const auto& key = item.key();
        require_argument(key == "window_size" || key == "head_size" || key == "middle_end" ||
                             key == "min_weight" || key == "tail_threshold" || key == "adaptive" ||
                             key == "memory_budget" || key == "use_reorder" ||
                             key == "rerank_type" || key == "rerank_io" ||
                             key == "build_thread_count",
                         "invalid config param: " + key);
    }
    param->build_thread_count = read_count(json, "build_thread_count", 1);
    require_argument(
        param->build_thread_count > 0 && param->build_thread_count <= tiered::Term::RADIX,
        "invalid build_thread_count");
    if (json.Contains("adaptive")) {
        require_argument(json["adaptive"].IsBool(), "adaptive must be a boolean");
        c.adaptive = json["adaptive"].GetBool();
    }
    if (c.adaptive) {
        for (const auto* name : {"head_size", "middle_end", "min_weight", "tail_threshold"}) {
            require_argument(!json.Contains(name),
                             "adaptive and manual layout settings are exclusive");
        }
    }
    if (json.Contains("memory_budget")) {
        const auto b = json["memory_budget"];
        require_argument(c.adaptive &&
                             (b.IsNumberUnsigned() ||
                              (b.IsNumberInteger() && b.GetInnerJson()->get<int64_t>() > 0)) &&
                             b.GetUint64() > 0,
                         "memory_budget must be positive bytes in adaptive mode");
        c.memory_budget = b.GetUint64();
    }
    require_argument(!json.Contains("use_reorder") || json["use_reorder"].IsBool(),
                     "use_reorder must be a boolean");
    if (json.Contains("use_reorder") && json["use_reorder"].GetBool()) {
        if (json.Contains("rerank_type")) {
            const auto& type = json["rerank_type"];
            require_argument(
                type.IsString() && (type.GetString() == "fp16" || type.GetString() == "fp32"),
                "rerank_type must be fp16 or fp32");
            param->fp16 = type.GetString() == "fp16";
        }
        require_argument(json.Contains("rerank_io") && json["rerank_io"].IsObject(),
                         "use_reorder requires rerank_io");
        const auto& io = json["rerank_io"];
        require_argument(io.Contains("type") && io["type"].IsString() &&
                             io["type"].GetString() == "async_io" && io.Contains("file_path") &&
                             io["file_path"].IsString() && !io["file_path"].GetString().empty() &&
                             io.GetInnerJson()->size() == 2,
                         "expected rerank_io with async_io and file_path");
        param->path = io["file_path"].GetString();
        require_argument(param->path.find('\0') == std::string::npos, "invalid file_path");
    } else {
        require_argument(!json.Contains("rerank_type") && !json.Contains("rerank_io"),
                         "rerank_type and rerank_io require use_reorder");
    }
    c.window_size = read_count(json, "window_size", c.window_size);
    c.head_size = read_count(json, "head_size", c.head_size);
    c.middle_end = read_count(json, "middle_end", c.middle_end);
    c.min_weight = read_weight(json, "min_weight", c.min_weight);
    c.tail_threshold = read_weight(json, "tail_threshold", c.tail_threshold);
    require_argument(c.window_size == 4096 || c.window_size == 8192,
                     "window_size must be 4096 or 8192");
    if (c.adaptive && !json.Contains("window_size")) {
        c.window_size = 0;  // Let the planner choose independently for each block.
    }
    require_argument(c.head_size > 0 && c.head_size < c.middle_end,
                     "require 0 < head_size < middle_end");
    require_argument(c.min_weight <= c.tail_threshold, "min_weight exceeds tail_threshold");
    return param;
}

SindiTiered::SindiTiered(const ParamPtr& param, const IndexCommonParam& common)
    : InnerIndexInterface(std::static_pointer_cast<TieredParameter>(param), common),
      config_(std::static_pointer_cast<TieredParameter>(param)->config),
      common_(common),
      rerank_path_(std::static_pointer_cast<TieredParameter>(param)->path),
      fp16_(std::static_pointer_cast<TieredParameter>(param)->fp16) {
}

void
SindiTiered::InitFeatures() {
    index_feature_list_->SetFeature(IndexFeature::SUPPORT_EXPORT_IDS, false);
    if (config_.adaptive || !rerank_path_.empty()) {
        index_feature_list_->SetFeatures({IndexFeature::SUPPORT_DESERIALIZE_BINARY_SET,
                                          IndexFeature::SUPPORT_DESERIALIZE_READER_SET,
                                          IndexFeature::SUPPORT_DESERIALIZE_FILE,
                                          IndexFeature::SUPPORT_SERIALIZE_BINARY_SET,
                                          IndexFeature::SUPPORT_SERIALIZE_FILE});
    }
    index_feature_list_->SetFeatures({IndexFeature::SUPPORT_BUILD,
                                      IndexFeature::SUPPORT_GET_STATS,
                                      IndexFeature::SUPPORT_KNN_SEARCH,
                                      IndexFeature::SUPPORT_KNN_SEARCH_WITH_ID_FILTER,
                                      IndexFeature::SUPPORT_SEARCH_CONCURRENT,
                                      IndexFeature::SUPPORT_METRIC_TYPE_INNER_PRODUCT});
}

using tiered::Postings;
using tiered::Term;
using tiered::WeightProfile;

namespace {
void
unpack(std::vector<std::vector<uint64_t>>& buckets,
       std::vector<Term>& terms,
       const std::shared_ptr<SafeThreadPool>& pool,
       uint32_t threads) {
    if (threads <= 1 || !pool || pool->RequiresInlineExecution()) {
        for (uint32_t b = 0; b < Term::RADIX; ++b) {
            Term::Unpack(b, buckets[b], terms);
        }
    } else {
        std::vector<std::vector<Term>> lists(Term::RADIX);
        std::atomic<uint32_t> next{0};
        auto work = [&]() {
            for (auto i = next.fetch_add(1); i < Term::RADIX; i = next.fetch_add(1)) {
                Term::Unpack(i, buckets[i], lists[i]);
            }
        };
        std::vector<std::future<void>> jobs;
        jobs.reserve(threads - 1);
        try {
            for (uint32_t i = 1; i < threads; ++i) {
                jobs.push_back(pool->GeneralEnqueue(work));
            }
            work();
            for (auto& job : jobs) {
                job.get();
            }
        } catch (...) {
            for (auto& job : jobs) {
                if (job.valid()) {
                    job.wait();
                }
            }
            throw;
        }
        uint64_t count = 0;
        for (const auto& list : lists) {
            count += list.size();
        }
        terms.reserve(count);
        for (auto& list : lists) {
            terms.insert(terms.end(), list.begin(), list.end());
            std::vector<Term>().swap(list);
        }
    }
    std::sort(terms.begin(), terms.end(), [](const Term& x, const Term& y) { return x.id < y.id; });
}

Postings
make_postings(const SparseVector* vectors,
              uint32_t rows,
              const tiered::Config& config,
              uint64_t budget,
              const std::shared_ptr<SafeThreadPool>& pool,
              uint32_t threads) {
    std::vector<std::vector<uint64_t>> buckets(Term::RADIX);
    if (config.adaptive) {
        WeightProfile profile;
        for (uint32_t i = 0; i < rows; ++i) {
            const auto& v = vectors[i];
            for (uint32_t j = 0; j < v.len_; ++j) {
                profile.Count(v.vals_[j]);
            }
        }
        if (config.memory_budget == 0) {
            // The soft target leaves room for up to 64 complete head entries
            // per row. Discarding even one match can dominate a short vector.
            constexpr uint64_t short_row_bytes = 64 * sizeof(uint32_t);
            budget = std::max(rows * short_row_bytes, profile.nonzero * 8 / 5);
        }
        const bool fits = config.memory_budget == 0 && profile.nonzero <= budget / 4;
        const auto cutoff = fits ? 1U : profile.Threshold(budget, config.memory_budget != 0);
        for (uint32_t i = 0; i < rows; ++i) {
            const auto& doc = vectors[i];
            uint32_t best = 0;
            bool kept = false;
            auto add = [&](uint32_t j, uint32_t code) {
                const auto term = doc.ids_[j];
                buckets[Term::Bucket(term)].push_back(Term::PackCode(term, i, code));
            };
            for (uint32_t j = 0; j < doc.len_; ++j) {
                const float w = doc.vals_[j];
                if (w == 0) {
                    continue;
                }
                if (w > doc.vals_[best] || (w == doc.vals_[best] && doc.ids_[j] < doc.ids_[best])) {
                    best = j;
                }
                const auto code = WeightProfile::Encode(w);
                if (code >= cutoff) {
                    add(j, code);
                    kept = true;
                }
            }
            if (!kept && doc.len_ > 0 && doc.vals_[best] > 0) {
                add(best, WeightProfile::Encode(doc.vals_[best]));
            }
        }
    } else {
        for (uint32_t i = 0; i < rows; ++i) {
            const auto& doc = vectors[i];
            for (uint32_t j = 0; j < doc.len_; ++j) {
                const auto w = doc.vals_[j];
                if (w < config.min_weight || w < 0.5F / Term::SCALE) {
                    continue;
                }
                const auto term = doc.ids_[j];
                buckets[Term::Bucket(term)].push_back(Term::Pack(term, i, w));
            }
        }
    }
    std::vector<Term> terms;
    unpack(buckets, terms, pool, threads);
    Postings postings;
    postings.Construct(terms, rows, config, budget);
    return postings;
}

}  // namespace

uint64_t
SindiTiered::GetMemoryUsage() const {
    uint64_t bytes = labels_.capacity() * sizeof(int64_t);
    for (const auto& block : blocks_) {
        bytes += block.postings.Bytes();
    }
    return bytes + (reranker_ ? reranker_->Bytes() : 0);
}

std::string
SindiTiered::GetStats() const {
    auto layouts = nlohmann::json::array();
    for (const auto& b : blocks_) {
        const auto& p = b.postings;
        layouts.push_back({{"first_row", b.first},
                           {"window_size", p.Window()},
                           {"head_bits", p.HeadBits()},
                           {"middle_bits", p.Window() == 8192 ? 3 : 4},
                           {"tail_bits", p.TailBits()},
                           {"head_cap", p.HeadCap()},
                           {"middle_cap", p.MiddleCap()},
                           {"head", p.HeadSize()},
                           {"middle", p.MiddleSize()},
                           {"tail", p.TailSize()}});
    }
    return nlohmann::json({{"adaptive", config_.adaptive},
                           {"blocks", layouts},
                           {"memory_bytes", GetMemoryUsage()},
                           {"rerank_memory_bytes", reranker_ ? reranker_->Bytes() : 0},
                           {"rerank_disk_bytes", reranker_ ? reranker_->DiskBytes() : 0}})
        .dump();
}

std::vector<int64_t>
SindiTiered::Build(const DatasetPtr& base) {
    require_argument(labels_.empty(), "sindi_tiered supports a single build");
    require_argument(base && base->GetNumElements() > 0 && base->GetNumElements() <= UINT32_MAX,
                     "expected 1 to UINT32_MAX sparse documents");
    const auto n = static_cast<uint32_t>(base->GetNumElements());
    const auto* vectors = base->GetSparseVectors();
    const auto* ids = base->GetIds();
    require_argument(ids != nullptr && vectors != nullptr, "missing sparse documents or labels");
    std::vector<int64_t> labels(ids, ids + n);
    {
        std::unordered_set<int64_t> seen;
        std::vector<uint32_t> tmp;
        const float limit =
            fp16_ && !rerank_path_.empty() ? 65504.0F : std::numeric_limits<float>::max();
        for (uint32_t i = 0; i < n; ++i) {
            require_argument(seen.insert(ids[i]).second, "duplicate document label");
            check_row(vectors[i], tmp, limit);
        }
    }
    const auto label_bytes = labels.capacity() * sizeof(int64_t);
    auto reserved = label_bytes;
    if (!rerank_path_.empty()) {
        reserved += (uint64_t(n) + 1) * sizeof(uint32_t) + 4096;
    }
    require_argument(config_.memory_budget == 0 || reserved < config_.memory_budget,
                     "memory_budget too small for labels and rerank offsets");
    const auto room = config_.memory_budget > 0 ? config_.memory_budget - reserved : 0;
    std::vector<Block> blocks;
    uint64_t used = label_bytes;
    auto build = [&](auto& self, uint32_t start, uint32_t count) -> void {
        if (count <= Postings::MAX_ROWS) {
            try {
                const auto budget = room / n * count + ((room % n) * count) / n;
                auto p = make_postings(vectors + start,
                                       count,
                                       config_,
                                       budget,
                                       thread_pool_,
                                       static_cast<uint32_t>(build_thread_count_));
                used += p.Bytes();
                blocks.push_back({start, std::move(p)});
                return;
            } catch (const std::overflow_error&) {
                if (count == 1) {
                    throw;
                }
            }
        }
        // The row and posting offsets inside a block stay 32-bit.
        self(self, start, count / 2);
        self(self, start + count / 2, count - count / 2);
    };
    build(build, 0, n);
    std::shared_ptr<tiered::Reranker> disk;
    if (!rerank_path_.empty()) {
        disk = std::make_shared<tiered::Reranker>(rerank_path_, fp16_, common_);
        disk->Build(vectors, n);
        used += disk->Bytes();
    }
    require_argument(config_.memory_budget == 0 || used <= config_.memory_budget,
                     "index exceeds memory_budget");
    blocks_ = std::move(blocks);
    labels_ = std::move(labels);
    reranker_ = std::move(disk);
    return {};
}

DatasetPtr
SindiTiered::KnnSearch(const DatasetPtr& query,
                       int64_t k,
                       const std::string& parameters,
                       const FilterPtr& filter,
                       Allocator* allocator) const {
    require_argument(
        k > 0 && query && query->GetNumElements() == 1 && query->GetSparseVectors() != nullptr,
        "expected a single sparse query and positive k");
    const auto& v = query->GetSparseVectors()[0];
    std::vector<uint32_t> tmp;
    check_row(v, tmp, std::numeric_limits<float>::max());
    const auto json = JsonType::Parse(parameters.empty() ? "{}" : parameters);
    require_argument(json.IsObject(), "expected a search object");
    const auto search = json.Contains(NAME) ? json[NAME] : json;
    require_argument(search.IsObject(), "expected sindi_tiered search object");
    for (const auto& item : search.GetInnerJson()->items()) {
        const auto& key = item.key();
        require_argument(key == "n_candidate" || key == "filter_callback_limit" ||
                             key == "rerank_candidates" || key == "query_prune_ratio" ||
                             key == "timeout_ms",
                         "invalid search param: " + key);
    }
    tiered::Scratch work;
    if (search.Contains("timeout_ms")) {
        const auto value = search["timeout_ms"];
        require_argument(value.IsNumber(), "timeout_ms must be numeric");
        const double ms = value.GetInnerJson()->get<double>();
        require_argument(std::isfinite(ms) && ms >= 0, "invalid timeout_ms");
        work.timer.emplace().SetThreshold(ms);
    }
    // Only the in-memory tiers see the pruned query. Disk reranking uses v.
    auto coarse = v;
    std::vector<float> weights;
    if (search.Contains("query_prune_ratio")) {
        const auto ratio = search["query_prune_ratio"];
        require_argument(ratio.IsNumber(), "query_prune_ratio must be numeric");
        const float prune = ratio.GetFloat();
        require_argument(prune >= 0 && prune < 1, "query_prune_ratio must be in [0, 1)");
        if (prune > 0 && v.len_ > 1) {
            Vector<std::pair<uint32_t, float>> ranked(allocator_);
            sort_sparse_vector(v, ranked);
            const auto keep = static_cast<uint64_t>((1.0F - prune) * static_cast<float>(v.len_));
            coarse.len_ = static_cast<uint32_t>(std::clamp<uint64_t>(keep, 1, v.len_));
            tmp.resize(coarse.len_);
            weights.resize(coarse.len_);
            for (uint32_t i = 0; i < coarse.len_; ++i) {
                tmp[i] = ranked[i].first;
                weights[i] = ranked[i].second;
            }
            coarse.ids_ = tmp.data();
            coarse.vals_ = weights.data();
        }
    }
    auto candidates = read_count(search, "n_candidate", 1800);
    require_argument(candidates > 0, "n_candidate must be positive");
    uint64_t limit = read_count(search, "filter_callback_limit", 0);
    if (!filter || limit == 0) {
        limit = std::numeric_limits<uint64_t>::max();
    }
    const auto rerank = read_count(search, "rerank_candidates", reranker_ ? candidates : 0);
    require_argument(rerank == 0 || reranker_ != nullptr, "rerank_candidates requires use_reorder");
    const auto count = static_cast<uint32_t>(std::min(k, GetNumElements()));
    const uint32_t depth = std::min(std::max(count, rerank), static_cast<uint32_t>(labels_.size()));
    std::vector<tiered::Hit> merged;
    for (const auto& b : blocks_) {
        if (limit == 0) {
            break;
        }
        auto allow = [&](uint32_t row) {
            return !filter || filter->CheckValid(labels_[row + b.first]);
        };
        const auto& p = b.postings;
        auto run = [&]<unsigned bits, bool adaptive>() {
            p.Search<bits, adaptive>(
                coarse.ids_, coarse.vals_, coarse.len_, depth, candidates, limit, allow, work);
        };
        if (p.Window() == 8192) {
            if (config_.adaptive) {
                run.template operator()<13, true>();
            } else {
                run.template operator()<13, false>();
            }
        } else {
            if (config_.adaptive) {
                run.template operator()<12, true>();
            } else {
                run.template operator()<12, false>();
            }
        }
        if (blocks_.size() > 1) {
            // Each block can have a different tail code width and dictionary.
            work.lookup.clear();
            work.touched.clear();
            for (const auto& h : work.hits) {
                merged.push_back({h.score, h.row + b.first});
            }
            const auto take = std::min<uint64_t>(depth, merged.size());
            std::partial_sort(
                merged.begin(), merged.begin() + static_cast<int64_t>(take), merged.end());
            merged.resize(take);
        }
    }
    auto& hits = blocks_.size() == 1 ? work.hits : merged;
    if (rerank != 0) {
        reranker_->Rank(v, hits, count, labels_, work);
    }
    work.CheckDeadline();
    auto [result, distances, ids] = create_fast_dataset(
        static_cast<int64_t>(hits.size()), allocator != nullptr ? allocator : allocator_);
    for (uint64_t i = 0; i < hits.size(); ++i) {
        const auto& hit = hits[i];
        ids[i] = labels_[hit.row];
        distances[i] = rerank != 0 ? -hit.score : 1.0F - hit.score;
    }
    // DatasetImpl borrows its allocator. Keep the index-owned one alive
    // if the caller holds a result across an index reload.
    if (allocator == nullptr || allocator == allocator_) {
        struct OwnedResult {
            std::shared_ptr<Allocator> owner;
            DatasetPtr data;
        };
        auto storage = std::make_shared<OwnedResult>(common_.allocator_, result);
        return {storage, result.get()};
    }
    return result;
}

std::vector<int64_t>
SindiTiered::Add(const DatasetPtr& /*base*/) {
    throw VsagException(ErrorType::UNSUPPORTED_INDEX_OPERATION, "sindi_tiered is build-only");
}
DatasetPtr
SindiTiered::RangeSearch(const DatasetPtr& /*query*/,
                         float /*radius*/,
                         const std::string& /*parameters*/,
                         const FilterPtr& /*filter*/,
                         int64_t /*limit*/) const {
    throw VsagException(ErrorType::UNSUPPORTED_INDEX_OPERATION, "sindi_tiered supports k-NN only");
}
void
SindiTiered::Serialize(StreamWriter& writer) const {
    if (!config_.adaptive && rerank_path_.empty()) {
        throw VsagException(ErrorType::UNSUPPORTED_INDEX_OPERATION, "manual in-memory layout");
    }
    require_argument(!labels_.empty(), "cannot serialize an unbuilt tiered index");
    using tiered::Snapshot;
    Snapshot::Writer out{writer};
    out(Snapshot::MAGIC);
    out(dim_);
    out(static_cast<uint32_t>(config_.adaptive));
    out(static_cast<uint32_t>(reranker_ ? (fp16_ ? 16 : 32) : 0));
    out(labels_);
    out(static_cast<uint32_t>(blocks_.size()));
    for (uint64_t b = 0; b < blocks_.size(); ++b) {
        const auto end =
            b + 1 < blocks_.size() ? blocks_[b + 1].first : static_cast<uint32_t>(labels_.size());
        out(end);
        Snapshot::Visit(out, blocks_[b].postings);
    }
    if (reranker_) {
        Snapshot::SaveDisk(out, *reranker_);
    }
}

void
SindiTiered::Deserialize(StreamReader& reader) {
    if (!config_.adaptive && rerank_path_.empty()) {
        throw VsagException(ErrorType::UNSUPPORTED_INDEX_OPERATION, "manual in-memory layout");
    }
    require_argument(labels_.empty(), "tiered index is already initialized");
    using tiered::Snapshot;
    Snapshot::Reader in{reader, reader.Length()};
    uint64_t version = 0;
    int64_t dim = 0;
    uint32_t adaptive = 0;
    uint32_t precision = 0;
    in(version);
    in(dim);
    in(adaptive);
    in(precision);
    Snapshot::Require(version == Snapshot::MAGIC && dim == dim_ &&
                      adaptive == static_cast<uint32_t>(config_.adaptive) &&
                      precision == (rerank_path_.empty() ? 0U : (fp16_ ? 16U : 32U)));
    std::vector<int64_t> labels;
    in(labels);
    Snapshot::Require(!labels.empty() && labels.size() <= UINT32_MAX);
    uint32_t count = 0;
    in(count);
    Snapshot::Require(count > 0 && count <= labels.size());
    uint64_t used = labels.capacity() * sizeof(int64_t);
    std::vector<Block> blocks;
    uint32_t start = 0;
    for (uint32_t b = 0; b < count; ++b) {
        uint32_t end = 0;
        in(end);
        Snapshot::Require(end > start && end <= labels.size());
        blocks.push_back({start, {}});
        auto& p = blocks.back().postings;
        Snapshot::Visit(in, p);
        Snapshot::Restore(p, end - start, config_.adaptive);
        if (config_.adaptive && config_.window_size != 0) {
            Snapshot::Require(p.Window() == config_.window_size);
        }
        used += p.Bytes();
        start = end;
    }
    Snapshot::Require(start == labels.size());
    std::shared_ptr<tiered::Reranker> rank;
    if (precision != 0) {
        rank = std::make_shared<tiered::Reranker>(rerank_path_, fp16_, common_);
        Snapshot::LoadDisk(in, *rank, labels.size());
        used += rank->Bytes();
    }
    require_argument(config_.memory_budget == 0 || used <= config_.memory_budget,
                     "loaded index exceeds memory_budget");
    blocks_ = std::move(blocks);
    labels_ = std::move(labels);
    reranker_ = std::move(rank);
}
}  // namespace vsag
