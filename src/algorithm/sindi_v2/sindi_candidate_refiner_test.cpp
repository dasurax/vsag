// Copyright 2024-present the vsag project
// SPDX-License-Identifier: Apache-2.0

#include "sindi_candidate_refiner.h"

#include <array>
#include <future>

#include "impl/allocator/safe_allocator.h"
#include "impl/filter/white_list_filter.h"
#include "impl/searcher/search_execution_context.h"
#include "impl/thread_pool/default_thread_pool.h"
#include "sindi_v2_parameter.h"
#include "unittest.h"

using namespace vsag;

TEST_CASE("SINDIV2 refinement preserves full posting scores and parallel admission",
          "[ut][SINDIV2][concurrent]") {
    const bool signed_values = GENERATE(false, true);
    const bool remap = GENERATE(false, true);
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    auto quantization = std::make_shared<QuantizationParams>();
    constexpr uint32_t windows = 4;
    constexpr uint32_t per_window = 320;
    constexpr uint32_t total = windows * per_window;
    constexpr uint32_t vocabulary = 257;
    MutableSindiTermDataCell population(
        vocabulary, per_window, allocator.get(), SparseValueQuantizationType::FP16, quantization);
    for (uint32_t doc = 0; doc < total; ++doc) {
        std::array<uint32_t, 96> ids;
        std::array<float, 96> weights;
        for (uint32_t i = 0; i < ids.size(); ++i) {
            ids[i] = (doc * 37 + i * 13) % vocabulary;
            weights[i] = (1.0F + static_cast<float>((doc + i * 7) % 30)) / 16;
            if (signed_values && doc % 17 == 0 && i == 0) {
                weights[i] *= -1;
            }
        }
        population.InsertVector({static_cast<uint32_t>(ids.size()), ids.data(), weights.data()},
                                doc);
    }
    ImmutableSindiTermDataCell cell(vocabulary,
                                    per_window,
                                    remap,
                                    SparseValueQuantizationType::FP16,
                                    quantization,
                                    allocator.get());
    for (uint32_t i = 0; i < windows; ++i) {
        population.SortByValue(i);
        cell.AppendWindow(population.GetWindow(i));
    }
    SindiCandidateRefiner refiner(cell,
                                  per_window,
                                  remap,
                                  SparseValueQuantizationType::FP16,
                                  quantization,
                                  total,
                                  allocator.get());
    REQUIRE(refiner.GetMemoryUsage() > 0);
    std::array<uint32_t, 11> terms{2, 19, 35, 50, 79, 100, 122, 141, 213, 250, vocabulary + 1};
    std::array<float, 11> weights{3, 2.5, 2, 1.75, 1.5, 1.2, 1, .8, .7, .5, 3.5};
    SparseVector query{static_cast<uint32_t>(terms.size()), terms.data(), weights.data()};
    SINDIV2SearchParameter params;
    params.query_prune_ratio = .2F;
    params.term_prune_ratio = GENERATE(0.0F, 0.5F);
    params.term_retain_threshold = uint64_t{64} * windows;
    auto computer = std::make_shared<SparseTermComputer>(query, params, allocator.get(), windows);
    SindiQueryContext context(allocator.get());
    const auto prepared_terms = refiner.PrepareQuery(computer);
    Vector<SindiCandidateRefiner::Candidate> coarse(allocator.get());
    for (uint32_t wi = 0; wi < windows; ++wi) {
        std::array<float, per_window> raw{};
        context.profile_work = true;
        context.scanned_postings = 0;
        cell.QueryWindow(raw.data(), wi, computer, true, context);
        for (const bool prepared : {false, true}) {
            std::array<float, per_window> optimized{};
            SindiQueryContext mapped(allocator.get());
            mapped.profile_work = true;
            mapped.BeginScratchWindow();
            refiner.QueryWindow(optimized.data(),
                                wi,
                                computer,
                                mapped,
                                prepared ? prepared_terms : std::vector<uint32_t>{});
            REQUIRE(optimized == raw);
            REQUIRE(mapped.mapped_query_terms == context.mapped_query_terms);
            REQUIRE(mapped.scanned_postings == context.scanned_postings);
            mapped.ClearWindowScratch(optimized.data(), per_window);
            REQUIRE(std::all_of(
                optimized.begin(), optimized.end(), [](float value) { return value == 0; }));
        }
        for (uint32_t i = 0; i < per_window; ++i) {
            if (raw[i] < 0) {
                coarse.emplace_back(raw[i], wi * per_window + i);
            }
        }
    }
    REQUIRE(coarse.size() > 16);
    // Independent exhaustive oracle: add each omitted posting, retaining coarse arithmetic order.
    auto expected = coarse;
    for (auto& candidate : expected) {
        const auto& window = cell.GetWindows()[candidate.second / per_window];
        for (uint32_t t = 0; t < computer->sorted_query_.size(); ++t) {
            const auto [term, weight] = computer->sorted_query_[t];
            const auto found = std::find(
                window.sorted_global_terms.begin(), window.sorted_global_terms.end(), term);
            const auto local =
                remap ? static_cast<uint32_t>(found - window.sorted_global_terms.begin()) : term;
            if (local + 1 >= window.offsets.size()) {
                continue;
            }
            const auto begin = window.offsets[local];
            const auto count = window.offsets[local + 1] - begin;
            const auto skipped = t < computer->pruned_len_ ? computer->GetTermScanCount(count) : 0;
            for (uint32_t i = begin + skipped; i < begin + count; ++i) {
                if (window.id_payloads[i] == candidate.second % per_window) {
                    candidate.first +=
                        weight * sindi_datacell_utils::DecodeValue(
                                     window.value_payloads.data() + i * sizeof(uint16_t),
                                     SparseValueQuantizationType::FP16,
                                     quantization.get());
                }
            }
        }
    }
    std::sort(expected.begin(), expected.end());
    auto serial = coarse;
    REQUIRE(refiner.Refine(computer, serial, nullptr, nullptr, &prepared_terms));
    std::sort(serial.begin(), serial.end());
    REQUIRE(serial == expected);

    for (const uint32_t workers : {0U, 3U}) {
        SearchExecutionContext resources(workers);
        for (const bool prefetch : {false, true}) {
            std::optional<SearchExecutionReservation> reservation;
            if (prefetch) {
                reservation.emplace(resources);
                reservation->extra = resources.TryReserve(1);
            }
            SindiRefinementExecution execution;
            execution.resources = &resources;
            execution.requested = prefetch ? 3 : 4;
            execution.profile_cpu = true;
            auto actual = coarse;
            Timer timer;
            timer.SetThreshold(10000);
            REQUIRE(refiner.Refine(
                computer, actual, &timer, &execution, nullptr, prefetch ? &*reservation : nullptr));
            std::sort(actual.begin(), actual.end());
            REQUIRE(actual == serial);
            REQUIRE(execution.granted <= execution.requested);
            REQUIRE(resources.busy == (prefetch ? reservation->extra : 0));
            REQUIRE(resources.callers == (prefetch ? 1 : 0));
            auto expired = coarse;
            timer.SetThreshold(0);
            REQUIRE(!refiner.Refine(computer, expired, &timer, &execution));
            REQUIRE(expired == coarse);
        }
        REQUIRE(resources.busy == 0);
        REQUIRE(resources.callers == 0);
        if (resources.pool) {
            auto actual = coarse;
            resources.pool
                ->GeneralEnqueue([&] {
                    SindiRefinementExecution nested;
                    nested.resources = &resources;
                    nested.requested = 4;
                    if (!refiner.Refine(computer, actual, nullptr, &nested) ||
                        nested.granted != 1) {
                        throw std::logic_error("nested refinement did not run inline");
                    }
                })
                .get();
            std::sort(actual.begin(), actual.end());
            REQUIRE(actual == serial);
        }
    }

    SearchExecutionContext interrupted(3);
    if (interrupted.slots >= 3) {
        class InterruptedPool : public DefaultThreadPool {
        public:
            explicit InterruptedPool(bool fail) : DefaultThreadPool(3), fail_(fail) {
            }
            std::future<void>
            Enqueue(std::function<void()> task) override {
                if (++submissions_ == 2) {
                    if (fail_) {
                        throw std::runtime_error("injected submission failure");
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(20));
                }
                return DefaultThreadPool::Enqueue(std::move(task));
            }

        private:
            bool fail_;
            uint32_t submissions_{0};
        };
        for (const bool fail : {false, true}) {
            interrupted.pool =
                std::make_shared<SafeThreadPool>(std::make_shared<InterruptedPool>(fail));
            SindiRefinementExecution execution;
            execution.resources = &interrupted;
            execution.requested = 4;
            auto actual = coarse;
            Timer timer;
            timer.SetThreshold(fail ? 10000 : 10);
            if (fail) {
                REQUIRE_THROWS_AS(refiner.Refine(computer, actual, &timer, &execution),
                                  std::runtime_error);
            } else {
                REQUIRE(!refiner.Refine(computer, actual, &timer, &execution));
            }
            REQUIRE(actual == coarse);
            REQUIRE(interrupted.busy == 0);
            REQUIRE(interrupted.callers == 0);
        }
    }
}

TEST_CASE("Immutable SINDI skips filter calls once the refinement shortlist fills",
          "[ut][SINDIV2][ImmutableSindiTermDataCell]") {
    constexpr uint32_t window_size = 2;
    constexpr uint64_t limit = 2;
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    auto quantization = std::make_shared<QuantizationParams>();
    MutableSindiTermDataCell staging(
        4, window_size, allocator.get(), SparseValueQuantizationType::FP32, quantization);
    ImmutableSindiTermDataCell cell(
        4, window_size, false, SparseValueQuantizationType::FP32, quantization, allocator.get());
    uint32_t term = 1;
    std::array<float, 8> weights{9, 5, 4, 1, 4, 3, 8, 2};
    for (uint32_t id = 0; id < weights.size(); ++id) {
        staging.InsertVector({1, &term, &weights[id]}, id);
    }
    for (uint32_t window = 0; window < staging.GetWindowCount(); ++window) {
        cell.AppendWindow(staging.GetWindow(window));
    }

    SindiCandidateRefiner refiner(cell,
                                  window_size,
                                  false,
                                  SparseValueQuantizationType::FP32,
                                  quantization,
                                  weights.size(),
                                  allocator.get());
    float query_weight = 1;
    SparseVector query{1, &term, &query_weight};
    SINDIV2SearchParameter params;
    params.query_prune_ratio = 0;
    auto computer = std::make_shared<SparseTermComputer>(query, params, allocator.get());
    SindiQueryContext context(allocator.get());
    std::vector<int64_t> checked;
    auto filter = std::make_shared<WhiteListFilter>([&checked](int64_t id) {
        checked.push_back(id);
        return id != 0;
    });
    float cutoff = 0;
    using Candidate = SindiCandidateRefiner::Candidate;
    Vector<Candidate> candidates(allocator.get());
    for (uint32_t window = 0; window < cell.GetWindowCount(); ++window) {
        std::array<float, window_size> dists{};
        cell.QueryWindow(dists.data(), window, computer, true, context);
        REQUIRE(!refiner.CollectWindowCandidates(
            dists.data(), window, computer, context, filter, limit, cutoff, candidates, nullptr));
    }

    // IDs 1 and 2 fill the shortlist. ID 4 ties the cutoff and ID 6 improves it.
    REQUIRE(checked == std::vector<int64_t>({0, 1, 2, 4, 6}));
    std::sort(candidates.begin(), candidates.end());
    const Vector<Candidate> expected({{-8.0F, 6}, {-5.0F, 1}}, allocator.get());
    REQUIRE(candidates == expected);
    REQUIRE(cutoff == -5.0F);
}
