// Copyright 2024-present the vsag project
// SPDX-License-Identifier: Apache-2.0

#include "sindi_candidate_refiner.h"

#include <array>
#include <bit>
#include <numeric>
#include <queue>

#include "datacell/sindi_datacell_utils.h"
#include "impl/searcher/search_execution_context.h"
#include "impl/searcher/sindi_cpu_timer.h"
#include "storage/parallel_deserialize_utils.h"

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
      candidate_lookup_(allocator) {
    build_lookup(documents);
    build_directory(documents);
}

void
SindiCandidateRefiner::build_lookup(uint64_t documents) {
    auto& lookup = candidate_lookup_;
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
    const uint64_t extra_bytes = std::min<uint64_t>(32 * documents, cell_.GetMemoryUsage() / 5);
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
    bytes_ += bytes;
}

// Keep shortlist partitioning out of the per-posting loop to limit register pressure.
__attribute__((noinline)) void
SindiCandidateRefiner::Trim(Vector<Candidate>& candidates, uint64_t limit) {
    if (candidates.size() <= limit) {
        return;
    }
    std::nth_element(
        candidates.begin(), candidates.begin() + static_cast<int64_t>(limit), candidates.end());
    candidates.resize(limit);
}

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
    const auto& window = windows_[window_id];
    const auto window_start = window_id * window_size_;
    for (const auto& [term, _] : query_context.mapped_query_terms) {
        const auto begin = window.offsets[term];
        const auto count = computer->GetTermScanCount(window.offsets[term + 1] - begin);
        const auto* ids = window.id_payloads.data() + begin;
        for (uint32_t i = 0; i < count; ++i) {
            const auto id = window_start + ids[i];
            const float dist = std::exchange(dists[ids[i]], 0.0F);
            const bool promising = dist < 0.0F && dist <= cutoff;
            if (!promising) {
                continue;
            }
            if (filter == nullptr || filter->CheckValid(id)) {
                candidates.emplace_back(dist, id);
                if (candidates.size() == 2 * limit) {
                    Trim(candidates, limit);
                }
                if (candidates.size() == limit) {
                    cutoff = std::max_element(candidates.begin(), candidates.end())->first;
                }
            }
            if (filter_callback_remaining != nullptr && *filter_callback_remaining == 0) {
                return true;
            }
        }
    }
    return false;
}

void
SindiCandidateRefiner::build_directory(uint64_t documents) {
    const auto num_windows = windows_.size();
    const auto term_count = cell_.GetTermDictCount();
    if (num_windows == 0 || term_count == 0 || (documents == 0U)) {
        return;
    }
    const uint64_t baseline_bytes = (cell_.GetMemoryUsage() + bytes_);
    const uint64_t budget = baseline_bytes / 5;
    // The directory favors corpus-wide posting mass, independent of query logs.
    const auto max_hot = std::min<uint64_t>(
        {8192,
         term_count,
         (budget / 6) / (sizeof(TermDescriptor) * num_windows + sizeof(uint32_t))});
    if ((max_hot == 0U) || uint64_t{term_count} * sizeof(uint64_t) > budget) {
        return;
    }
    std::vector<uint64_t> mass(term_count, 0);
    for (const auto& window : windows_) {
        for (uint32_t local = 0; local + 1 < window.offsets.size(); ++local) {
            if (window.offsets[local] == window.offsets[local + 1]) {
                continue;
            }
            const auto term = remap_term_ids_ ? window.sorted_global_terms[local] : local;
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
    hot_terms_.reserve(best.size());
    while (!best.empty()) {
        hot_terms_.push_back(best.top().second);
        best.pop();
    }
    std::sort(hot_terms_.begin(), hot_terms_.end());
    descriptors_.resize(hot_terms_.size() * num_windows);
    for (uint32_t wi = 0; wi < num_windows; ++wi) {
        const auto& window = windows_[wi];
        const auto& lists = candidate_lookup_[wi].lists;
        auto entry = lists.begin();
        for (uint64_t i = 0; i < hot_terms_.size(); ++i) {
            const auto local = cell_.GetLocalTerm(window, hot_terms_[i]);
            if (!local) {
                continue;
            }
            while (entry != lists.end() && entry->term < *local) {
                ++entry;
            }
            descriptors_[i * num_windows + wi] = {
                *local,
                window.offsets[*local],
                window.offsets[*local + 1] - window.offsets[*local],
                entry != lists.end() && entry->term == *local
                    ? static_cast<uint32_t>(entry - lists.begin())
                    : UINT32_MAX};
        }
    }
    bytes_ +=
        descriptors_.capacity() * sizeof(TermDescriptor) + hot_terms_.capacity() * sizeof(uint32_t);
}

std::vector<uint32_t>
SindiCandidateRefiner::PrepareQuery(const SparseTermComputerPtr& computer) const {
    std::vector<uint32_t> hot_terms;
    if (!hot_terms_.empty()) {
        hot_terms.reserve(computer->sorted_query_.size());
        for (const auto& term : computer->sorted_query_) {
            const auto& ids = hot_terms_;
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
                ? cell_.GetLocalTerm(window, computer->GetTerm(t)).value_or(UINT32_MAX)
                : descriptors_[static_cast<uint64_t>(hot) * windows_.size() + window_id].local;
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
                              SindiRefinementExecution* execution,
                              const std::vector<uint32_t>* prepared_terms,
                              SearchExecutionReservation* reservation) const {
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
            const auto& lookup = candidate_lookup_[window_id];
            for (uint32_t t = 0; t < computer->sorted_query_.size(); ++t) {
                if (timer != nullptr && timer->CheckOvertime()) {
                    return false;
                }
                const auto term_id = computer->sorted_query_[t].first;
                const auto weight = computer->sorted_query_[t].second;
                const auto hot = hot_terms.empty() ? UINT32_MAX : hot_terms[t];
                const auto* descriptor =
                    hot == UINT32_MAX
                        ? nullptr
                        : &descriptors_[static_cast<uint64_t>(hot) * windows_.size() + window_id];
                const auto term = descriptor
                                      ? descriptor->local
                                      : cell_.GetLocalTerm(window, term_id).value_or(UINT32_MAX);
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

                if (count - scanned >= 32) {
                    if (descriptor) {
                        entry = descriptor->entry == UINT32_MAX ? nullptr
                                                                : &lookup.lists[descriptor->entry];
                    } else {
                        const auto it =
                            std::lower_bound(lookup.lists.begin(),
                                             lookup.lists.end(),
                                             term,
                                             [](const CandidatePostingLookup& item, uint32_t key) {
                                                 return item.term < key;
                                             });
                        entry = it != lookup.lists.end() && it->term == term ? &*it : nullptr;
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
                                add_posting(*(first + (position - 1)), slot);
                            }
                        }

                        continue;
                    }
                }
                for (auto it = first; it != last; ++it) {
                    const auto doc = static_cast<uint16_t>(it->second - window_begin);
                    if (entry == nullptr) {
                        const auto* pos = std::find(ids + scanned, ids + count, doc);
                        while (pos != ids + count) {
                            add_posting(*it, static_cast<uint32_t>(pos - ids));
                            pos = std::find(pos + 1, ids + count, doc);
                        }
                        continue;
                    }
                    const auto* slots = lookup.slots.data() + entry->slots;
                    if (entry->bitmap != NO_CANDIDATE_BITMAP) {
                        const auto word = entry->bitmap + doc / 64U;
                        const auto bit = uint64_t{1} << (doc % 64U);
                        const auto mask = lookup.masks[word];
                        if ((mask & bit) != 0) {
                            const auto slot =
                                slots[lookup.ranks[word] + std::popcount(mask & (bit - 1))];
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

    // Partition complete windows to preserve arithmetic order and worker-local scratch.
    SindiRefinementExecution serial;
    auto& work = execution == nullptr ? serial : *execution;
    std::vector<uint64_t> windows{0};
    if (work.requested > 1) {
        for (uint64_t i = 1; i < working.size(); ++i) {
            if (working[i - 1].second / window_size_ != working[i].second / window_size_) {
                windows.push_back(i);
            }
        }
    }
    windows.push_back(working.size());
    const auto count = windows.size() - 1;
    auto* resources = work.resources;
    std::optional<SearchExecutionReservation> local;
    work.granted = 1;
    if (count > 1 && work.requested > 1 && resources != nullptr && resources->pool &&
        !resources->pool->RequiresInlineExecution()) {
        // A speculative CPU read has already accounted for this caller.
        if (reservation == nullptr) {
            reservation = &local.emplace(*resources);
        }
        const auto extra = resources->TryReserve(std::min<uint64_t>(count, work.requested) - 1);
        reservation->extra += extra;
        work.granted += extra;
    }
    // Allocate scratch on the caller before starting work with a borrowed allocator.
    std::vector<Vector<uint16_t>> positions;
    positions.reserve(work.granted);
    for (uint32_t slot = 0; slot < work.granted; ++slot) {
        positions.emplace_back(candidates.get_allocator());
        if (working.size() > 1 && working.size() <= std::numeric_limits<uint16_t>::max()) {
            positions.back().resize(window_size_, 0);
        }
    }
    const auto run = [&](uint32_t slot) {
        const auto begin = windows[count * slot / work.granted];
        const auto end = windows[count * (slot + 1) / work.granted];
        if (!refine_windows(begin, end, positions[slot])) {
            stopped.store(true, std::memory_order_relaxed);
        }
    };
    if (work.granted == 1) {
        run(0);
    } else {
        std::vector<SindiCpuTime> cpu(work.granted);
        TaskBatch tasks(*resources->pool, work.granted - 1);
        for (uint32_t slot = 1; slot < work.granted; ++slot) {
            tasks.Submit([&, slot] {
                SearchExecutionWorkerCompletion done(reservation);
                SindiCpuTimer timer(work.profile_cpu, cpu[slot]);
                run(slot);
            });
        }
        run(0);
        tasks.Run();
        if (work.profile_cpu) {
            for (uint32_t slot = 1; slot < work.granted; ++slot) {
                work.worker_cpu_available &= cpu[slot].available;
                work.worker_cpu_ns += cpu[slot].nanoseconds;
            }
        }
    }
    if (stopped.load(std::memory_order_relaxed)) {
        return false;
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
