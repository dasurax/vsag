// Copyright 2024-present the vsag project
// SPDX-License-Identifier: Apache-2.0

#include "sindi_tiered.h"

#include <cmath>
#include <numeric>

#include "unittest.h"
#include "vsag/vsag.h"

namespace vsag {
namespace {
constexpr auto PARAMS = R"({"dtype":"sparse","metric_type":"ip","dim":1024,
 "index_param":{"head_size":1,"middle_end":2,"window_size":4096}})";

struct CountingFilter final : Filter {
    bool
    CheckValid(int64_t id) const override {
        ++calls;
        return id != 42;
    }
    mutable uint32_t calls{0};
};

DatasetPtr
dataset(SparseVector* rows, int64_t n = 1, int64_t* ids = nullptr) {
    return Dataset::Make()->Dim(1024)->NumElements(n)->SparseVectors(rows)->Ids(ids)->Owner(false);
}

TEST_CASE("Tiered sparse search combines disjoint postings", "[ut][SindiTiered]") {
    auto index = Factory::CreateIndex("sindi_tiered", PARAMS).value();
    // Term 9 seeds row 0. The middle of term 9 scores row 1.
    // Row 2 wins only after the forward contribution of term 9.
    uint32_t terms[] = {9, 11, UINT32_MAX};
    uint32_t unsorted[] = {UINT32_MAX, 9};
    float a[] = {1.0F}, b[] = {0.75F, 0.5F}, c[] = {1.0F, 0.5F}, w[] = {1.0F, 1.0F, 1.0F};
    SparseVector docs[] = {{1, terms, a}, {2, terms, b}, {2, unsorted, c}};
    int64_t labels[] = {902, 17, 42};
    auto base = dataset(docs, 3, labels);
    REQUIRE(index->Build(base).has_value());
    REQUIRE(index->GetNumElements() == 3);
    REQUIRE(index->GetMemoryUsage() > 0);
    REQUIRE_FALSE(index->Build(base).has_value());
    SparseVector v{3, terms, w};
    auto q = dataset(&v);
    const std::string search = R"({"sindi_tiered":{"n_candidate":3}})";
    auto all = index->KnnSearch(q, 5, search).value();
    REQUIRE(all->GetDim() == 3);
    REQUIRE(all->GetIds()[0] == 42);
    REQUIRE(all->GetIds()[1] == 17);
    REQUIRE(all->GetIds()[2] == 902);
    REQUIRE(std::fabs(all->GetDistances()[0] + 0.5F) < 1e-5F);
    REQUIRE(std::fabs(all->GetDistances()[1] + 0.25F) < 1e-5F);
    REQUIRE(index->KnnSearch(q, 1, search).value()->GetIds()[0] == 42);
    auto filter = std::make_shared<CountingFilter>();
    auto kept = index->KnnSearch(q, 2, search, filter).value();
    REQUIRE(kept->GetDim() == 2);
    REQUIRE(kept->GetIds()[0] == 17);
    REQUIRE(kept->GetIds()[1] == 902);
    REQUIRE(filter->calls == 3);
    filter->calls = 0;
    auto limited =
        index->KnnSearch(q, 3, R"({"sindi_tiered":{"filter_callback_limit":1}})", filter).value();
    REQUIRE(filter->calls == 1);
    REQUIRE(limited->GetDim() == 1);
    REQUIRE(limited->GetIds()[0] == 902);
    REQUIRE_FALSE(index->Add(base).has_value());
    REQUIRE_FALSE(index->Serialize().has_value());
    REQUIRE_FALSE(index->RangeSearch(q, 0.5F, search).has_value());
    REQUIRE_FALSE(index->KnnSearch(q, 1, R"({"sindi_tiered":{"n_candidate":0}})").has_value());
    REQUIRE_FALSE(index->KnnSearch(q, 1, R"({"sindi_tiered":{"unknown":2}})").has_value());
    REQUIRE_FALSE(
        index->KnnSearch(q, 1, R"({"sindi_tiered":{"filter_callback_limit":-1}})").has_value());
    uint32_t miss = 53;
    v.len_ = 1;
    v.ids_ = &miss;
    REQUIRE(index->KnnSearch(q, 1, search).value()->GetDim() == 0);
}

TEST_CASE("Tiered sparse search keeps row and window boundaries", "[ut][SindiTiered]") {
    const auto width = GENERATE(4096U, 8192U);
    auto index =
        Factory::CreateIndex(
            "sindi_tiered",
            std::string(
                R"({"dtype":"sparse","metric_type":"ip","dim":1024,"index_param":{"window_size":)") +
                std::to_string(width) + R"(,"head_size":3,"middle_end":4}})")
            .value();
    std::vector<SparseVector> docs(2 * width + 1);
    std::vector<int64_t> labels(docs.size());
    std::iota(labels.begin(), labels.end(), int64_t(1) << 34);
    uint32_t term = 17;
    float val = 1.0F;
    docs[0] = docs[width - 1] = docs[2 * width] = SparseVector{1, &term, &val};
    REQUIRE(index->Build(dataset(docs.data(), docs.size(), labels.data())).has_value());
    auto result = index->KnnSearch(dataset(docs.data()), 2, "{}").value();
    REQUIRE(result->GetDim() == 2);
    REQUIRE(result->GetIds()[0] == labels[0]);
    REQUIRE(result->GetIds()[1] == labels[width - 1]);
    auto selected =
        index
            ->KnnSearch(
                dataset(docs.data()), 1, "{}", std::function<bool(int64_t)>([&](int64_t id) {
                    return id != labels.back();
                }))
            .value();
    REQUIRE(selected->GetDim() == 1);
    REQUIRE(selected->GetIds()[0] == labels.back());
}

TEST_CASE("Tiered sparse index rejects invalid input without publishing a partial build",
          "[ut][SindiTiered]") {
    const std::string prefix = R"({"dtype":"sparse","metric_type":"ip","dim":1024,"index_param":)";
    for (auto bad : {R"({"window_size":123})",
                     R"({"head_size":0})",
                     R"({"middle_end":1})",
                     R"({"min_weight":2})",
                     R"({"tail_threshold":-1})",
                     R"({"unknown":1})"}) {
        REQUIRE_FALSE(Factory::CreateIndex("sindi_tiered", prefix + bad + "}").has_value());
    }
    REQUIRE_FALSE(
        Factory::CreateIndex("sindi_tiered", R"({"dtype":"sparse","metric_type":"l2","dim":1024})")
            .has_value());
    auto index = Factory::CreateIndex("sindi_tiered", PARAMS).value();
    uint32_t ids[] = {8, 8};
    float values[] = {1, 2};
    SparseVector rows[] = {{2, ids, values}, {1, ids, values}};
    int64_t labels[] = {9, 10};
    auto base = dataset(rows, 2, labels);
    REQUIRE_FALSE(index->Build(base).has_value());
    ids[1] = 7;
    values[1] = -1;
    REQUIRE_FALSE(index->Build(base).has_value());
    values[1] = 1;
    labels[1] = 9;
    REQUIRE_FALSE(index->Build(base).has_value());
    REQUIRE(index->GetNumElements() == 0);
    labels[1] = 10;
    REQUIRE(index->Build(base).has_value());
    values[0] = std::numeric_limits<float>::infinity();
    REQUIRE_FALSE(index->KnnSearch(dataset(rows), 1, "{}").has_value());
}

TEST_CASE("Tiered candidate cutoff preserves ties across a full shortlist", "[ut][SindiTiered]") {
    auto index = Factory::CreateIndex("sindi_tiered", PARAMS).value();
    std::vector<SparseVector> docs(20);
    std::vector<int64_t> labels(docs.size());
    std::iota(labels.begin(), labels.end(), 123);
    std::array<std::array<uint32_t, 2>, 20> ids{};
    float values[] = {1.0F, 0.5F};
    std::array<uint32_t, 21> terms{};
    std::iota(terms.begin(), terms.end(), 0U);
    std::array<float, 21> weights;
    weights.fill(1);
    for (uint32_t i = 0; i < 20; i++) {
        ids[i] = {i + 1, 0};
        docs[i] = {2, ids[i].data(), values};
    }
    index->Build(dataset(docs.data(), 20, labels.data())).value();
    SparseVector q{21, terms.data(), weights.data()};
    auto got = index->KnnSearch(dataset(&q), 3, R"({"sindi_tiered":{"n_candidate":5}})").value();
    REQUIRE(got->GetDim() == 3);
    for (int i = 0; i < 3; ++i) {
        REQUIRE(got->GetIds()[i] == labels[i]);
        REQUIRE(std::fabs(got->GetDistances()[i] + 0.5F) < 1e-5F);
    }
}
}  // namespace
}  // namespace vsag
