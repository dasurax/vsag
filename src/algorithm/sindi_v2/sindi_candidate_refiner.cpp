// Copyright 2024-present the vsag project
// SPDX-License-Identifier: Apache-2.0

#include "sindi_candidate_refiner.h"

#include <array>
#include <bit>
#include <cmath>
#include <future>
#include <numeric>
#include <optional>
#include <queue>

#include "datacell/sindi_datacell_utils.h"
#include "impl/searcher/search_execution_context.h"
#include "impl/searcher/sindi_cpu_timer.h"
#include "simd/fp16_simd.h"

namespace vsag {
namespace {
constexpr uint32_t CANDIDATE_LOOKUP_MIN_POSTINGS = 256;
constexpr uint32_t CANDIDATE_BITMAP_MIN_POSTINGS = 4096;
constexpr uint32_t NO_CANDIDATE_BITMAP = std::numeric_limits<uint32_t>::max();
}  // namespace

SindiCandidateRefiner::SindiCandidateRefiner(const ImmutableSindiTermDataCell& cell,
                                             uint32_t window_size,
                                             bool remap_term_ids,
                                             SparseValueQuantizationType quantization,
                                             QuantizationParamsPtr quantization_params,
                                             uint64_t documents,
                                             Allocator* allocator)
    : cell_(cell),
      windows_(cell.GetWindows()),
      window_size_(window_size),
      remap_term_ids_(remap_term_ids),
      sparse_value_quant_type_(quantization),
      value_code_size_(sindi_datacell_utils::GetValueCodeSize(quantization)),
      quantization_params_(std::move(quantization_params)),
      allocator_(allocator),
      candidate_lookup_(allocator),
      term_count_(cell.GetTermDictCount()),
      documents_(documents),
      base_bytes_(cell.GetMemoryUsage()) {
    build_lookup(documents);
    build_screening_tables();
}

void
SindiCandidateRefiner::build_lookup(uint64_t documents) {
    const auto base_bytes = base_bytes_;
    Vector<CandidateWindowLookup> lookup(allocator_);
    lookup.reserve(windows_.size());
    Vector<uint16_t> scratch(allocator_);
    const uint32_t bitmap_words = (window_size_ + 63U) / 64U;
    // Assign the extra bitmap space to the longest lists first, across all windows.
    constexpr uint32_t min_extra_list = 512;
    std::array<uint64_t, CANDIDATE_BITMAP_MIN_POSTINGS> lengths{};
    for (const auto& window : windows_) {
        for (uint32_t term = 1; term < window.offsets.size(); ++term) {
            const auto count = window.offsets[term] - window.offsets[term - 1];
            if (count >= min_extra_list && count < lengths.size()) {
                ++lengths[count];
            }
        }
    }
    const uint64_t extra_bytes = std::min<uint64_t>(32 * documents, base_bytes / 5);
    uint64_t ties = extra_bytes / (bitmap_words * (sizeof(uint64_t) + sizeof(uint16_t)));
    uint32_t cutoff = CANDIDATE_BITMAP_MIN_POSTINGS - 1;
    while (cutoff > min_extra_list && ties >= lengths[cutoff]) {
        ties -= lengths[cutoff--];
    }
    const auto needs_bitmap = [cutoff](uint32_t count, uint64_t& remaining) {
        if (count == cutoff && remaining != 0) {
            --remaining;
            return true;
        }
        return count > cutoff;
    };
    for (const auto& window : windows_) {
        auto& entries = lookup.emplace_back(allocator_);
        uint64_t slot_count = 0;
        uint32_t list_count = 0;
        uint64_t dense_count = 0;
        auto planned_ties = ties;
        for (uint32_t term = 1; term < window.offsets.size(); ++term) {
            const auto count = window.offsets[term] - window.offsets[term - 1];
            if (count >= CANDIDATE_LOOKUP_MIN_POSTINGS && count <= 65536U) {
                slot_count += count;
                ++list_count;
                dense_count += static_cast<uint64_t>(needs_bitmap(count, planned_ties));
            }
        }
        entries.lists.reserve(list_count);
        entries.slots.reserve(slot_count);
        entries.masks.reserve(dense_count * bitmap_words);
        entries.ranks.reserve(dense_count * bitmap_words);
        for (uint32_t term = 1; term < window.offsets.size(); ++term) {
            const auto begin = window.offsets[term - 1];
            const auto count = window.offsets[term] - begin;
            if (count < CANDIDATE_LOOKUP_MIN_POSTINGS || count > 65536U) {
                continue;
            }
            const auto* ids = window.id_payloads.data() + begin;
            const auto offset = static_cast<uint32_t>(entries.slots.size());
            entries.slots.resize(static_cast<uint64_t>(offset) + count);
            scratch.resize(count);
            auto* slots = entries.slots.data() + offset;
            std::array<uint32_t, 256> low{};
            std::array<uint32_t, 256> high{};
            for (uint32_t i = 0; i < count; ++i) {
                ++low[ids[i] & 255U];
                ++high[ids[i] >> 8U];
            }
            std::exclusive_scan(low.begin(), low.end(), low.begin(), 0U);
            std::exclusive_scan(high.begin(), high.end(), high.begin(), 0U);
            for (uint32_t i = 0; i < count; ++i) {
                scratch[low[ids[i] & 255U]++] = static_cast<uint16_t>(i);
            }
            for (const auto slot : scratch) {
                slots[high[ids[slot] >> 8U]++] = slot;
            }
            auto& entry = entries.lists.emplace_back(
                CandidatePostingLookup{term - 1, offset, NO_CANDIDATE_BITMAP});
            if (needs_bitmap(count, ties) &&
                entries.masks.size() <= NO_CANDIDATE_BITMAP - bitmap_words &&
                std::adjacent_find(slots, slots + count, [ids](uint16_t a, uint16_t b) {
                    return ids[a] == ids[b];
                }) == slots + count) {
                entry.bitmap = static_cast<uint32_t>(entries.masks.size());
                entries.masks.resize(entries.masks.size() + bitmap_words, 0);
                entries.ranks.resize(entries.masks.size());
                auto* mask = entries.masks.data() + entry.bitmap;
                for (uint32_t i = 0; i < count; ++i) {
                    mask[ids[i] / 64U] |= uint64_t{1} << (ids[i] % 64U);
                }
                uint32_t rank = 0;
                for (uint32_t word = 0; word < bitmap_words; ++word) {
                    entries.ranks[entry.bitmap + word] = static_cast<uint16_t>(rank);
                    rank += std::popcount(mask[word]);
                }
            }
        }
    }
    uint64_t bytes = lookup.capacity() * sizeof(CandidateWindowLookup);
    for (const auto& window : lookup) {
        bytes += window.lists.capacity() * sizeof(CandidatePostingLookup);
        bytes += window.slots.capacity() * sizeof(uint16_t);
        bytes += window.masks.capacity() * sizeof(uint64_t);
        bytes += window.ranks.capacity() * sizeof(uint16_t);
    }
    candidate_lookup_.swap(lookup);
    bytes_ += bytes;
}

namespace {
// Keep shortlist partitioning out of the per-posting loop to limit register pressure.
__attribute__((noinline)) void
trim_shortlist(Vector<SindiCandidateRefiner::Candidate>& candidates, uint64_t limit) {
    std::nth_element(
        candidates.begin(), candidates.begin() + static_cast<int64_t>(limit), candidates.end());
    candidates.resize(limit);
}

template <typename Consume>
bool
visit_scored_window(float* dists,
                    const ImmutableSINDIWindow& window,
                    InnerIdType window_start,
                    const SparseTermComputerPtr& computer,
                    const SindiQueryContext& query_context,
                    Consume consume) {
    for (const auto& [term, _] : query_context.mapped_query_terms) {
        const auto begin = window.offsets[term];
        const auto count = computer->GetTermScanCount(window.offsets[term + 1] - begin);
        const auto* ids = window.id_payloads.data() + begin;
        for (uint32_t i = 0; i < count; ++i) {
            const auto local_id = ids[i];
            const float dist = std::exchange(dists[local_id], 0.0F);
            if (dist < 0.0F && consume(dist, window_start + local_id)) {
                return true;
            }
        }
    }
    return false;
}
}  // namespace

bool
SindiCandidateRefiner::CollectWindowCandidates(float* dists,
                                               uint32_t window_id,
                                               const SparseTermComputerPtr& computer,
                                               const SindiQueryContext& query_context,
                                               const FilterPtr& filter,
                                               uint64_t limit,
                                               float& cutoff,
                                               Vector<Candidate>& candidates,
                                               const uint64_t* filter_callback_remaining) const {
    const auto collect = [&](float dist, InnerIdType id) {
        if (!(dist <= cutoff)) {
            return false;
        }
        if (filter == nullptr || filter->CheckValid(id)) {
            candidates.emplace_back(dist, id);
            if (candidates.size() == 2 * limit) {
                trim_shortlist(candidates, limit);
            }
            if (candidates.size() == limit) {
                cutoff = std::max_element(candidates.begin(), candidates.end())->first;
            }
        }
        return filter_callback_remaining != nullptr && *filter_callback_remaining == 0;
    };
    return visit_scored_window(
        dists, windows_[window_id], window_id * window_size_, computer, query_context, collect);
}

namespace {
struct TermSignature {
    uint64_t a;
    uint64_t b;
    uint32_t group;
};
TermSignature
signature_for(uint32_t key) {
    uint32_t x = key;
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    x *= 0x846ca68bU;
    x ^= x >> 16;
    return {uint64_t{1} << (x & 63), uint64_t{1} << ((x >> 6) & 63), (x >> 12) & 7U};
}
}  // namespace

void
SindiCandidateRefiner::build_screening_tables() {
    auto& tables = screening_;
    const auto num_windows = windows_.size();
    const auto term_count = term_count_;
    if (num_windows == 0 || term_count == 0 || (documents_ == 0U)) {
        return;
    }
    const uint64_t baseline_bytes = (base_bytes_ + bytes_);
    const uint64_t budget = baseline_bytes / 5;
    // The directory favors corpus-wide posting mass, independent of query logs.
    const auto max_hot = std::min<uint64_t>(
        {8192,
         term_count,
         (budget / 6) / (sizeof(ScreenDescriptor) * num_windows + sizeof(uint32_t))});
    if ((max_hot == 0U) || uint64_t{term_count} * sizeof(uint64_t) > budget) {
        return;
    }
    std::vector<uint64_t> mass(term_count, 0);
    for (const auto& window : windows_) {
        for (uint32_t local = 0; local + 1 < window.offsets.size(); ++local) {
            auto term = remap_term_ids_ ? window.sorted_global_terms[local] : local;
            mass[term] += window.offsets[local + 1] - window.offsets[local];
        }
    }
    using Choice = std::pair<uint64_t, uint32_t>;
    std::priority_queue<Choice, std::vector<Choice>, std::greater<>> best;
    for (uint32_t t = 0; t < term_count; ++t) {
        if (mass[t] == 0U) {
            continue;
        }
        if (best.size() < max_hot || mass[t] > best.top().first) {
            if (best.size() == max_hot) {
                best.pop();
            }
            best.emplace(mass[t], t);
        }
    }
    tables.hot_terms.reserve(best.size());
    while (!best.empty()) {
        tables.hot_terms.push_back(best.top().second);
        best.pop();
    }
    std::sort(tables.hot_terms.begin(), tables.hot_terms.end());
    std::fill(mass.begin(), mass.end(), 0);
    for (uint32_t i = 0; i < tables.hot_terms.size(); ++i) {
        mass[tables.hot_terms[i]] = uint64_t{i} + 1;
    }
    tables.descriptors.resize(tables.hot_terms.size() * num_windows);
    const uint64_t directory_bytes = tables.descriptors.capacity() * sizeof(ScreenDescriptor) +
                                     tables.hot_terms.capacity() * sizeof(uint32_t);
    const bool signatures = documents_ <= (budget - directory_bytes) / sizeof(DocumentSignature);
    if (signatures) {
        tables.documents.resize(documents_);
    }
    const bool half = sparse_value_quant_type_ == SparseValueQuantizationType::FP16;
    tables.monotone = half && signatures;
    std::vector<uint32_t> seen(window_size_, UINT32_MAX);
    for (uint32_t wi = 0; wi < num_windows; ++wi) {
        const auto& window = windows_[wi];
        const auto& lookup = candidate_lookup_[wi];
        const uint64_t first = static_cast<uint64_t>(wi) * window_size_;
        std::fill(seen.begin(), seen.end(), UINT32_MAX);
        uint32_t entry = 0;
        for (uint32_t local = 0; local + 1 < window.offsets.size(); ++local) {
            const auto term = remap_term_ids_ ? window.sorted_global_terms[local] : local;
            const auto begin = window.offsets[local];
            const auto end = window.offsets[local + 1];
            while (entry < lookup.lists.size() && lookup.lists[entry].term < local) {
                ++entry;
            }
            if (mass[term] != 0U) {
                auto& d = tables.descriptors[(mass[term] - 1) * num_windows + wi];
                d.local = local;
                d.begin = begin;
                d.count = end - begin;
                if (entry < lookup.lists.size() && lookup.lists[entry].term == local) {
                    d.entry = entry;
                }
            }
            if (!signatures) {
                continue;
            }
            const auto code = signature_for(term);
            for (uint32_t i = begin; i < end; ++i) {
                const auto doc = window.id_payloads[i];
                if (first + doc >= tables.documents.size()) {
                    tables.monotone = false;
                    continue;
                }
                auto& s = tables.documents[first + doc];
                s.all[0] |= code.a;
                s.all[1] |= code.b;
                if (i - begin >= 64) {
                    s.tail[0] |= code.a;
                    s.tail[1] |= code.b;
                }
                if (half) {
                    uint16_t bits = 0;
                    std::memcpy(
                        &bits, window.value_payloads.data() + static_cast<uint64_t>(i) * 2, 2);
                    if (seen[doc] == local || bits >= 0x7c00U) {
                        tables.monotone = false;
                    }
                    seen[doc] = local;
                    s.maxima[code.group] = std::max(s.maxima[code.group], bits);
                }
            }
        }
    }
    bytes_ += directory_bytes + tables.documents.capacity() * sizeof(DocumentSignature);
}

std::optional<uint32_t>
SindiCandidateRefiner::get_local_term(const ImmutableSINDIWindow& window, uint32_t term) const {
    if (remap_term_ids_) {
        const auto it = std::lower_bound(
            window.sorted_global_terms.begin(), window.sorted_global_terms.end(), term);
        if (it == window.sorted_global_terms.end() || *it != term) {
            return std::nullopt;
        }
        return static_cast<uint32_t>(it - window.sorted_global_terms.begin());
    }
    if (window.offsets.empty() || term >= window.offsets.size() - 1) {
        return std::nullopt;
    }
    return term;
}

std::vector<uint32_t>
SindiCandidateRefiner::PrepareQuery(const SparseTermComputerPtr& computer) const {
    std::vector<uint32_t> hot_terms;
    if (!screening_.hot_terms.empty()) {
        hot_terms.reserve(computer->sorted_query_.size());
        for (const auto& term : computer->sorted_query_) {
            const auto& ids = screening_.hot_terms;
            const auto found = std::lower_bound(ids.begin(), ids.end(), term.first);
            hot_terms.push_back(found != ids.end() && *found == term.first
                                    ? static_cast<uint32_t>(found - ids.begin())
                                    : UINT32_MAX);
        }
    }
    return hot_terms;
}

void
SindiCandidateRefiner::QueryWindow(float* dists,
                                   uint32_t window_id,
                                   const SparseTermComputerPtr& computer,
                                   SindiQueryContext& query_context,
                                   const std::vector<uint32_t>& hot_terms) const {
    if (hot_terms.empty()) {
        cell_.QueryWindow(dists, window_id, computer, true, query_context);
        return;
    }
    const auto& window = windows_[window_id];
    auto& mapped = query_context.mapped_query_terms;
    mapped.clear();
    mapped.reserve(computer->pruned_len_);
    for (uint32_t t = 0; t < computer->pruned_len_; ++t) {
        const auto hot = hot_terms[t];
        const auto local =
            hot == UINT32_MAX
                ? get_local_term(window, computer->GetTerm(t)).value_or(UINT32_MAX)
                : screening_.descriptors[static_cast<uint64_t>(hot) * windows_.size() + window_id]
                      .local;
        if (local != UINT32_MAX && window.offsets[local] != window.offsets[local + 1]) {
            mapped.emplace_back(local, t);
        }
    }
    cell_.ScanMappedWindow(dists, window_id, computer, query_context);
}

bool
SindiCandidateRefiner::Refine(const SparseTermComputerPtr& computer,
                              Vector<Candidate>& candidates,
                              Timer* timer,
                              uint32_t finalists,
                              SindiRefinementExecution* execution,
                              const std::vector<uint32_t>* prepared_terms) const {
    const auto local_terms =
        prepared_terms == nullptr ? PrepareQuery(computer) : std::vector<uint32_t>{};
    const auto& hot_terms = prepared_terms == nullptr ? local_terms : *prepared_terms;
    Vector<Candidate> timed_candidates(candidates.get_allocator());
    if (timer != nullptr) {
        if (timer->CheckOvertime()) {
            return false;
        }
        timed_candidates = candidates;
    }
    auto& working = timer == nullptr ? candidates : timed_candidates;
    std::sort(working.begin(), working.end(), [](const Candidate& a, const Candidate& b) {
        return a.second < b.second;
    });

    std::vector<uint64_t> masks;
    if (!hot_terms.empty()) {
        const auto& query = computer->sorted_query_;
        const uint32_t nq = query.size();

        if (!screening_.documents.empty() && nq > 0 && nq <= 64) {
            std::array<TermSignature, 64> terms;
            bool bounded = screening_.monotone && finalists > 0 && finalists < working.size();
            for (uint32_t t = 0; t < nq; ++t) {
                terms[t] = signature_for(query[t].first);
                if (!(query[t].second <= 0) || !std::isfinite(query[t].second)) {
                    bounded = false;
                }
            }
            float threshold = 0.0F;
            if (bounded) {
                std::vector<float> scores;
                scores.reserve(working.size());
                for (const auto& cand : working) {
                    scores.push_back(-cand.first);
                }
                std::nth_element(scores.begin(),
                                 scores.begin() + static_cast<int64_t>(finalists) - 1,
                                 scores.end(),
                                 std::greater<>{});
                threshold = scores[finalists - 1];
            }
            // A residual of a retained query term lies after position 63 whenever a
            // list capped at 64 or more actually has a tail and ratio pruning is off.
            const bool tail_safe = computer->term_retain_ratio_ == 1.0F &&
                                   computer->term_retain_threshold_per_window_ >= 64;
            masks.reserve(working.size());
            for (uint64_t i = 0; i < working.size(); ++i) {
                if (i + 8 < working.size() && working[i + 8].second < screening_.documents.size()) {
                    __builtin_prefetch(&screening_.documents[working[i + 8].second], 0, 1);
                }
                const auto& cand = working[i];
                if (cand.second >= screening_.documents.size()) {
                    masks.push_back(UINT64_MAX);
                    continue;
                }
                const auto& s = screening_.documents[cand.second];
                uint64_t possible = 0;
                double gain = 0;
                for (uint32_t t = 0; t < nq; ++t) {
                    const auto& key = terms[t];
                    const auto* mask = t < computer->pruned_len_ && tail_safe ? s.tail : s.all;
                    if ((mask[0] & key.a) == 0 || (mask[1] & key.b) == 0) {
                        continue;
                    }
                    possible |= uint64_t{1} << t;
                    if (bounded && -cand.first < threshold) {
                        gain += static_cast<double>(-query[t].second) *
                                generic::FP16ToFloat(s.maxima[key.group]);
                    }
                }

                if (bounded && (possible != 0U) && -cand.first < threshold) {
                    const double upper = -static_cast<double>(cand.first) + gain;
                    const double guard = (static_cast<double>(nq) + 4) *
                                         std::numeric_limits<float>::epsilon() *
                                         (1.0 + std::abs(upper));
                    if (upper + guard < threshold) {
                        possible = 0;
                    }
                }
                masks.push_back(possible);
            }
        }
    }

    std::atomic<bool> stopped{false};
    const auto refine_windows = [&](uint64_t begin,
                                    uint64_t end,
                                    Vector<uint16_t>& candidate_positions) {
        auto first = working.begin() + static_cast<int64_t>(begin);
        const auto finish = working.begin() + static_cast<int64_t>(end);
        while (first != finish) {
            if (stopped.load(std::memory_order_relaxed)) {
                return false;
            }

            const auto window_id = static_cast<uint32_t>(first->second / window_size_);
            const auto window_begin = window_id * window_size_;
            const auto last = std::find_if(first, finish, [&](const Candidate& candidate) {
                return candidate.second - window_begin >= window_size_;
            });
            bool distinct = !candidate_positions.empty();
            const auto active = static_cast<uint32_t>(last - first);
            if (distinct) {
                for (auto it = first; it != last; ++it) {
                    auto& position = candidate_positions[it->second - window_begin];
                    if (position != 0) {
                        distinct = false;
                        break;
                    }
                    position = static_cast<uint16_t>(it - first + 1);
                }
            }
            const auto& window = windows_[window_id];
            const auto* lookup =
                window_id < candidate_lookup_.size() ? &candidate_lookup_[window_id] : nullptr;
            uint64_t group_mask = UINT64_MAX;
            const uint64_t offset = static_cast<uint64_t>(first - working.begin());
            if (!hot_terms.empty()) {
                if (!masks.empty()) {
                    group_mask = 0;
                    for (uint32_t i = 0; i < active; ++i) {
                        group_mask |= masks[offset + i];
                    }
                }
            }

            for (uint32_t t = 0; t < computer->sorted_query_.size(); ++t) {
                if (!hot_terms.empty()) {
                    if (!masks.empty() && (group_mask & (uint64_t{1} << t)) == 0) {
                        continue;
                    }
                }

                if (timer != nullptr && timer->CheckOvertime()) {
                    return false;
                }
                const auto term_id = computer->sorted_query_[t].first;
                const auto weight = computer->sorted_query_[t].second;
                const ScreenDescriptor* descriptor = nullptr;
                uint32_t term = UINT32_MAX;
                if (!hot_terms.empty()) {
                    const auto hot = hot_terms[t];
                    if (hot != UINT32_MAX) {
                        descriptor =
                            &screening_.descriptors[static_cast<uint64_t>(hot) * windows_.size() +
                                                    window_id];
                        term = descriptor->local;
                    } else {
                        term = get_local_term(window, term_id).value_or(UINT32_MAX);
                    }
                } else {
                    term = get_local_term(window, term_id).value_or(UINT32_MAX);
                }

                if (term == UINT32_MAX) {
                    continue;
                }
                const auto begin = descriptor ? descriptor->begin : window.offsets[term];
                const auto count =
                    descriptor ? descriptor->count : window.offsets[term + 1] - begin;
                const auto scanned =
                    t < computer->pruned_len_ ? computer->GetTermScanCount(count) : 0;
                if (scanned == count) {
                    continue;
                }
                const auto* ids = window.id_payloads.data() + begin;
                const auto* values =
                    window.value_payloads.data() + static_cast<uint64_t>(begin) * value_code_size_;
                const auto add_posting = [&, weight](Candidate& candidate, uint32_t slot) {
                    const auto* encoded = values + static_cast<uint64_t>(slot) * value_code_size_;
                    candidate.first +=
                        weight * sindi_datacell_utils::DecodeValue(
                                     encoded, sparse_value_quant_type_, quantization_params_.get());
                };
                const CandidatePostingLookup* entry = nullptr;

                if (descriptor != nullptr && lookup != nullptr && count - scanned >= 32) {
                    if (descriptor->entry != UINT32_MAX) {
                        entry = &lookup->lists[descriptor->entry];
                    }
                } else if (lookup != nullptr && count - scanned >= 32) {
                    const auto it = std::lower_bound(lookup->lists.begin(),
                                                     lookup->lists.end(),
                                                     term,
                                                     [](const CandidatePostingLookup& item,
                                                        uint32_t key) { return item.term < key; });
                    if (it != lookup->lists.end() && it->term == term) {
                        entry = &*it;
                    }
                }

                if (distinct && active >= 2) {
                    const auto tail = count - scanned;
                    const bool has_bitmap =
                        entry != nullptr && entry->bitmap != NO_CANDIDATE_BITMAP;
                    const auto probes =
                        has_bitmap ? active / 2 : active * (2 + std::bit_width(count));
                    if (entry == nullptr || tail <= probes) {
                        for (uint32_t slot = scanned; slot < count; ++slot) {
                            const auto position = candidate_positions[ids[slot]];
                            if (position != 0) {
                                if (!hot_terms.empty()) {
                                    if (!masks.empty() &&
                                        (masks[offset + position - 1] & (uint64_t{1} << t)) == 0) {
                                        continue;
                                    }
                                }
                                add_posting(*(first + (position - 1)), slot);
                            }
                        }

                        continue;
                    }
                }
                for (auto it = first; it != last; ++it) {
                    if (!hot_terms.empty()) {
                        if (!masks.empty() &&
                            (masks[it - working.begin()] & (uint64_t{1} << t)) == 0) {
                            continue;
                        }
                    }

                    const auto doc = static_cast<uint16_t>(it->second - window_begin);
                    if (entry == nullptr) {
                        const auto* pos = std::find(ids + scanned, ids + count, doc);
                        while (pos != ids + count) {
                            add_posting(*it, static_cast<uint32_t>(pos - ids));
                            pos = std::find(pos + 1, ids + count, doc);
                        }
                        continue;
                    }
                    const auto* slots = lookup->slots.data() + entry->slots;
                    if (entry->bitmap != NO_CANDIDATE_BITMAP) {
                        const auto word = entry->bitmap + doc / 64U;
                        const auto bit = uint64_t{1} << (doc % 64U);
                        const auto mask = lookup->masks[word];
                        if ((mask & bit) != 0) {
                            const auto slot =
                                slots[lookup->ranks[word] + std::popcount(mask & (bit - 1))];
                            if (slot >= scanned) {
                                add_posting(*it, slot);
                            }
                        }
                        continue;
                    }
                    const auto* pos = std::lower_bound(
                        slots, slots + count, doc, [ids](uint16_t slot, uint16_t id) {
                            return ids[slot] < id;
                        });
                    while (pos != slots + count && ids[*pos] == doc) {
                        if (*pos >= scanned) {
                            add_posting(*it, *pos);
                        }
                        ++pos;
                    }
                }
            }
            if (!candidate_positions.empty()) {
                for (auto it = first; it != last; ++it) {
                    candidate_positions[it->second - window_begin] = 0;
                }
            }
            first = last;
        }
        return true;
    };

    // Keep screening's global threshold above, and each document's term order intact.
    // Only complete windows may be split: candidate positions are worker-local scratch.
    std::vector<uint64_t> windows;
    std::optional<SearchExecutionReservation> reservation;
    uint32_t slots = 1;
    if (execution != nullptr) {
        execution->granted = 1;
        auto* resources = execution->resources;
        if (execution->requested > 1 && (resources != nullptr) && resources->pool &&
            !resources->pool->RequiresInlineExecution() && !working.empty() &&
            working.front().second / window_size_ != working.back().second / window_size_) {
            windows.push_back(0);
            for (uint64_t i = 1; i < working.size(); ++i) {
                if (working[i - 1].second / window_size_ != working[i].second / window_size_) {
                    windows.push_back(i);
                }
            }
            windows.push_back(working.size());
            const auto maximum = std::min<uint64_t>(execution->requested, windows.size() - 1);
            reservation.emplace(*resources, !execution->caller_reserved);
            reservation->extra = resources->TryReserve(maximum - 1);
            slots += reservation->extra;
            execution->granted = slots;
        }
    }
    // A document can be looked up directly when scanning a short posting tail is cheaper.
    // Allocate on the caller: its allocator need not support concurrent allocation.
    const auto prepare_positions = [&](Vector<uint16_t>& positions) {
        if (working.size() > 1 && working.size() <= std::numeric_limits<uint16_t>::max()) {
            positions.resize(window_size_, 0);
        }
    };
    if (slots == 1) {
        Vector<uint16_t> positions(candidates.get_allocator());
        prepare_positions(positions);
        if (!refine_windows(0, working.size(), positions)) {
            return false;
        }
    } else {
        std::vector<Vector<uint16_t>> positions;
        positions.reserve(slots);
        for (uint32_t slot = 0; slot < slots; ++slot) {
            positions.emplace_back(candidates.get_allocator());
            prepare_positions(positions.back());
        }
        std::vector<SindiCpuTime> cpu(slots);
        const auto run = [&](uint32_t slot) {
            SindiCpuTimer cpu_timer(execution->profile_cpu && slot != 0, cpu[slot]);
            try {
                const auto groups = windows.size() - 1;
                if (!refine_windows(windows[groups * slot / slots],
                                    windows[groups * (slot + 1) / slots],
                                    positions[slot])) {
                    stopped.store(true, std::memory_order_relaxed);
                }
            } catch (...) {
                stopped.store(true, std::memory_order_relaxed);
                throw;
            }
        };
        std::vector<std::future<void>> futures;
        futures.reserve(slots - 1);
        std::exception_ptr failure;
        try {
            for (uint32_t slot = 1; slot < slots; ++slot) {
                futures.push_back(execution->resources->pool->GeneralEnqueue(run, slot));
            }
            run(0);
        } catch (...) {
            failure = std::current_exception();
            stopped.store(true, std::memory_order_relaxed);
        }
        // Drain before releasing admission, scratch, or the query, including on timeout/error.
        for (auto& future : futures) {
            try {
                future.get();
            } catch (...) {
                if (failure == nullptr) {
                    failure = std::current_exception();
                }
            }
        }
        for (uint32_t slot = 0; slot < slots; ++slot) {
            if (execution->profile_cpu && slot != 0) {
                execution->worker_cpu_available &= cpu[slot].available;
                execution->worker_cpu_ns += cpu[slot].nanoseconds;
            }
        }
        if (failure != nullptr) {
            std::rethrow_exception(failure);
        }
        if (stopped.load(std::memory_order_relaxed)) {
            return false;
        }
    }
    if (timer != nullptr) {
        if (timer->CheckOvertime()) {
            return false;
        }
        candidates.swap(timed_candidates);
    }

    return true;
}

}  // namespace vsag
