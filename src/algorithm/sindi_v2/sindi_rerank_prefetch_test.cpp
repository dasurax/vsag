// Copyright 2024-present the vsag project
// SPDX-License-Identifier: Apache-2.0

#include "sindi_rerank_prefetch.h"

#include <numeric>

#include "unittest.h"

using namespace vsag;

TEST_CASE("SINDIV2 prefetch keeps duplicate finalists and all-hit or all-miss batches",
          "[ut][SINDIV2]") {
    const bool fail = GENERATE(false, true);
    const auto finalists = GENERATE(std::vector<InnerIdType>{2, 4, 2},
                                    std::vector<InnerIdType>{8, 9, 8},
                                    std::vector<InnerIdType>{9, 2, 4, 9});
    SindiV2SearchProfile profile;
    profile.enabled = true;
    SindiRerankPrefetch batch(&profile);
    const std::vector<std::pair<float, InnerIdType>> shortlist{{-8, 2}, {-6, 4}};
    const bool started =
        batch.Start(shortlist, 2, [fail](const InnerIdType* ids, float* scores, uint64_t n) {
            if (fail) {
                throw std::runtime_error("optional read failed");
            }
            for (uint64_t i = 0; i < n; ++i) {
                scores[i] = static_cast<float>(ids[i]);
            }
        });
    REQUIRE(started);
    // Repeated use must replace the per-batch reuse count, not accumulate it.
    for (uint32_t repeat = 0; repeat < 2; ++repeat) {
        std::vector<float> scores(finalists.size());
        std::vector<InnerIdType> required;
        batch.Rerank(finalists.data(),
                     scores.data(),
                     finalists.size(),
                     [&](const InnerIdType* ids, float* output, uint64_t n) {
                         required.insert(required.end(), ids, ids + n);
                         for (uint64_t i = 0; i < n; ++i) {
                             output[i] = static_cast<float>(ids[i]);
                         }
                     });
        uint64_t reused = 0;
        std::vector<InnerIdType> expected;
        for (const auto id : finalists) {
            if (id == 2 || id == 4) {
                ++reused;
            } else {
                expected.push_back(id);
            }
        }
        if (fail) {
            for (const auto id : finalists) {
                if (id == 2 || id == 4) {
                    expected.push_back(id);
                }
            }
        }
        REQUIRE(required == expected);
        REQUIRE(profile.prefetch_reused == (fail ? 0 : reused));
        for (uint64_t i = 0; i < finalists.size(); ++i) {
            REQUIRE(scores[i] == static_cast<float>(finalists[i]));
        }
    }
}

TEST_CASE("SINDIV2 speculative scores preserve order and recover from optional I/O failure",
          "[ut][SINDIV2]") {
    const std::vector<std::pair<float, InnerIdType>> shortlist{{-3, 8}, {-8, 2}, {-6, 4}, {-4, 9}};
    std::vector<InnerIdType> issued;
    std::vector<InnerIdType> required;
    SindiRerankPrefetch batch;
    const bool fail = GENERATE(false, true);
    batch.Start(shortlist, 2, [&](const InnerIdType* ids, float* values, uint64_t n) {
        issued.assign(ids, ids + n);
        if (fail) {
            throw std::runtime_error("speculative read failure");
        }
        for (uint32_t i = 0; i < n; ++i) {
            values[i] = static_cast<float>(ids[i]);
        }
    });
    const std::array<InnerIdType, 3> finalists{9, 4, 8};
    std::array<float, 3> scores{};
    batch.Rerank(finalists.data(),
                 scores.data(),
                 finalists.size(),
                 [&](const InnerIdType* ids, float* dest, uint64_t n) {
                     required.insert(required.end(), ids, ids + n);
                     for (uint32_t i = 0; i < n; ++i) {
                         dest[i] = static_cast<float>(ids[i]);
                     }
                 });
    REQUIRE(issued == std::vector<InnerIdType>{2, 4});
    if (!fail) {
        REQUIRE(required == std::vector<InnerIdType>{9, 8});
    } else {
        REQUIRE(std::find(required.begin(), required.end(), 2) == required.end());
    }
    REQUIRE(scores == std::array<float, 3>{9, 4, 8});
}

TEST_CASE("SINDIV2 parallel prefetch shares admission and drains optional failures",
          "[ut][SINDIV2][SINDIV2Parallel]") {
    const bool fail = GENERATE(false, true);
    const uint32_t workers = GENERATE(0U, 3U);
    SearchExecutionContext resources(workers);
    std::vector<std::pair<float, InnerIdType>> shortlist;
    shortlist.reserve(200);
    for (uint32_t i = 0; i < 200; ++i) {
        shortlist.emplace_back(-static_cast<float>(i), i);
    }
    std::array<std::atomic<uint32_t>, 200> reads{};
    std::atomic<uint32_t> active{0};
    SindiV2SearchProfile profile;
    profile.enabled = true;
    const std::array<InnerIdType, 5> finalists{5, 199, 62, 42, 188};
    std::array<float, 5> scores{};
    {
        SindiRerankPrefetch batch(&profile);
        const bool started = batch.Start(
            shortlist,
            144,
            [&](const InnerIdType* ids, float* values, uint64_t count) {
                struct Guard {
                    std::atomic<uint32_t>& active;
                    explicit Guard(std::atomic<uint32_t>& a) : active(a) {
                        ++active;
                    }
                    ~Guard() {
                        --active;
                    }
                } guard(active);
                for (uint32_t i = 0; i < count; ++i) {
                    ++reads[ids[i]];
                    values[i] = static_cast<float>(ids[i]);
                }
                if (fail && ids[count - 1] == 199) {
                    throw std::runtime_error("optional prefetch worker failed");
                }
            },
            &resources,
            2);
        uint32_t expected = resources.pool ? 1 : 0;
#if HAVE_LIBAIO
        expected = std::min(2U, resources.limit);
#endif
        REQUIRE(started == (expected != 0));
        REQUIRE(batch.Slots() == expected);
        REQUIRE(resources.busy == expected);
        std::vector<InnerIdType> required;
        batch.Rerank(finalists.data(),
                     scores.data(),
                     scores.size(),
                     [&](const InnerIdType* ids, float* values, uint64_t count) {
                         required.insert(required.end(), ids, ids + count);
                         for (uint32_t i = 0; i < count; ++i) {
                             values[i] = static_cast<float>(ids[i]);
                         }
                     });
        REQUIRE(active.load() == 0);
        for (uint32_t i = 0; i < finalists.size(); ++i) {
            REQUIRE(scores[i] == static_cast<float>(finalists[i]));
        }
        for (const auto id : required) {
            REQUIRE(std::find(finalists.begin(), finalists.end(), id) != finalists.end());
        }
        if (started) {
            REQUIRE(profile.prefetch_issued == 144);
            REQUIRE(profile.prefetch_reused == (fail ? 0 : 3));
            for (uint32_t id = 0; id < reads.size(); ++id) {
                REQUIRE(reads[id].load() == (id >= 56 ? 1 : 0));
            }
        }
    }
    REQUIRE(resources.busy == 0);
    REQUIRE(resources.callers == 0);

#if HAVE_LIBAIO
    if (resources.limit >= 2) {
        class RejectSecond : public DefaultThreadPool {
        public:
            RejectSecond() : DefaultThreadPool(2) {
            }
            std::future<void>
            Enqueue(std::function<void()> task) override {
                if (++count_ == 2) {
                    throw std::runtime_error("second submission rejected");
                }
                return DefaultThreadPool::Enqueue(std::move(task));
            }

        private:
            uint32_t count_{0};
        };
        const bool isolated = GENERATE(false, true);
        auto rejecting = std::make_shared<SafeThreadPool>(std::make_shared<RejectSecond>());
        if (isolated) {
            resources.reads = std::make_unique<SearchReadResources>(2);
            resources.reads->pool = rejecting;
        } else {
            resources.pool = rejecting;
        }
        SindiRerankPrefetch batch;
        std::atomic<uint64_t> completed{0};
        REQUIRE(!batch.Start(
            shortlist,
            144,
            [&](const InnerIdType*, float*, uint64_t n) {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
                completed += n;
            },
            &resources,
            2));
        REQUIRE(completed.load() == 72);
        REQUIRE(batch.Slots() == 0);
        if (isolated) {
            REQUIRE(resources.reads->GetSnapshot().busy == 0);
            REQUIRE(resources.reads->running.load() == 0);
        }
        REQUIRE(resources.busy == 0);
        REQUIRE(resources.callers == 0);
    }
#endif
}

#if HAVE_LIBAIO
TEST_CASE("SINDIV2 prefetch hands the caller to parallel foreground reads",
          "[ut][SINDIV2][SINDIV2Parallel]") {
    SearchExecutionContext resources(3);
    if (!resources.pool) {
        return;
    }
    SparseReadExecution reads;
    reads.resources = &resources;
    reads.requested = 4;
    const uint32_t count = IOContext::DEFAULT_REQUEST_COUNT + GENERATE(0U, 1U);
    std::vector<InnerIdType> ids(count);
    std::iota(ids.begin(), ids.end(), 0);
    std::vector<float> scores(count);
    SindiRerankPrefetch batch;
    const std::vector<std::pair<float, InnerIdType>> shortlist{{-1, count}};
    REQUIRE(batch.Start(
        shortlist, 1, [](const InnerIdType*, float* out, uint64_t) { out[0] = 1; }, &resources));
    batch.Rerank(
        ids.data(),
        scores.data(),
        count,
        [&](const InnerIdType* rows, float* out, uint64_t n) {
            REQUIRE(resources.callers == (n > IOContext::DEFAULT_REQUEST_COUNT ? 0U : 1U));
            ReadSparseRanges(reads, n, [&](uint64_t first, uint64_t size) {
                std::copy_n(rows + first, size, out + first);
            });
        },
        &reads);
    REQUIRE(std::equal(scores.begin(), scores.end(), ids.begin()));
    REQUIRE(resources.callers == 0);
    REQUIRE(resources.busy == 0);
}
#endif
