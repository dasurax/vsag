// Copyright 2024-present the vsag project
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "datacell/immutable_sindi_term_datacell.h"
#include "impl/searcher/search_execution_context.h"

namespace vsag {

struct SindiRefinementExecution {
    SearchExecutionContext* resources{nullptr};
    uint32_t requested{1};
    bool caller_reserved{false};
    bool profile_cpu{false};
    uint32_t granted{1};
    uint64_t worker_cpu_ns{0};
    bool worker_cpu_available{true};
};

// Optional, corpus-only acceleration for immutable postings. No serialized layout changes.
// The owning index publishes this object only after construction and holds its lifecycle lock
// throughout every search. All query state and parallel scratch remain invocation-local.
class SindiCandidateRefiner {
public:
    using Candidate = std::pair<float, InnerIdType>;

    SindiCandidateRefiner(const ImmutableSindiTermDataCell& cell,
                          uint32_t window_size,
                          bool remap_term_ids,
                          SparseValueQuantizationType quantization,
                          QuantizationParamsPtr quantization_params,
                          uint64_t documents,
                          Allocator* allocator);

    [[nodiscard]] uint64_t
    GetMemoryUsage() const {
        return bytes_;
    }

    // Resolve the corpus directory once per query; the returned slots remain query-local.
    [[nodiscard]] std::vector<uint32_t>
    PrepareQuery(const SparseTermComputerPtr& computer) const;

    void
    QueryWindow(float* dists,
                uint32_t window_id,
                const SparseTermComputerPtr& computer,
                SindiQueryContext& query_context,
                const std::vector<uint32_t>& hot_terms) const;

    bool
    CollectWindowCandidates(float* dists,
                            uint32_t window_id,
                            const SparseTermComputerPtr& computer,
                            const SindiQueryContext& query_context,
                            const FilterPtr& filter,
                            uint64_t limit,
                            float& cutoff,
                            Vector<Candidate>& candidates,
                            const uint64_t* filter_callback_remaining = nullptr) const;

    // Add only postings omitted by the coarse scan. A timed-out operation leaves input scores
    // intact. Whole windows partition the work, preserving per-document accumulation order.
    bool
    Refine(const SparseTermComputerPtr& computer,
           Vector<Candidate>& candidates,
           Timer* timer,
           uint32_t finalists,
           SindiRefinementExecution* execution,
           const std::vector<uint32_t>* prepared_terms = nullptr) const;

private:
    struct CandidatePostingLookup {
        uint32_t term;
        uint32_t slots;
        uint32_t bitmap;
    };

    struct CandidateWindowLookup {
        explicit CandidateWindowLookup(Allocator* allocator)
            : lists(allocator), slots(allocator), masks(allocator), ranks(allocator) {
        }

        Vector<CandidatePostingLookup> lists;
        Vector<uint16_t> slots;
        Vector<uint64_t> masks;
        Vector<uint16_t> ranks;
    };

    struct ScreenDescriptor {
        uint32_t local{UINT32_MAX};
        uint32_t begin{0};
        uint32_t count{0};
        uint32_t entry{UINT32_MAX};
    };
    struct DocumentSignature {
        uint64_t all[2]{};
        uint64_t tail[2]{};
        uint16_t maxima[8]{};
    };
    struct ScreeningTables {
        std::vector<uint32_t> hot_terms;
        std::vector<ScreenDescriptor> descriptors;
        std::vector<DocumentSignature> documents;
        bool monotone{false};
    };
    void
    build_lookup(uint64_t documents);
    void
    build_screening_tables();
    [[nodiscard]] std::optional<uint32_t>
    get_local_term(const ImmutableSINDIWindow& window, uint32_t term) const;

    const ImmutableSindiTermDataCell& cell_;
    const Vector<ImmutableSINDIWindow>& windows_;
    uint32_t window_size_;
    bool remap_term_ids_;
    SparseValueQuantizationType sparse_value_quant_type_;
    uint32_t value_code_size_;
    QuantizationParamsPtr quantization_params_;
    Allocator* allocator_;
    Vector<CandidateWindowLookup> candidate_lookup_;
    ScreeningTables screening_;
    uint32_t term_count_;
    uint64_t documents_;
    uint64_t base_bytes_;
    uint64_t bytes_{sizeof(SindiCandidateRefiner)};
};
}  // namespace vsag
