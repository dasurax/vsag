// Copyright 2024-present the vsag project
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace vsag::tiered {

// Build input is ordered by term, then by decreasing weight and increasing row.
// The upper 20 bits identify the term within a radix bucket. Fixed-point ordering
// keeps the sort deterministic even when the input contains many equal weights.
struct Term {
    uint32_t id;
    uint32_t count;
    const uint64_t* entries;

    static constexpr uint32_t RADIX = 4096;
    static constexpr float SCALE = 4096.0F;

    static uint32_t
    Bucket(uint32_t id) {
        return (id ^ (id >> 12)) & (RADIX - 1);
    }

    static uint64_t
    Pack(uint32_t id, uint32_t row, float weight) {
        const auto code = static_cast<uint32_t>(weight * SCALE + 0.5F);
        return (static_cast<uint64_t>(id >> 12) << 44) |
               (static_cast<uint64_t>(65535 - code) << 28) | row;
    }

    static uint32_t
    Row(uint64_t entry) {
        return entry & ((1U << 28) - 1);
    }

    static uint32_t
    Weight(uint64_t entry) {
        return 65535 - ((entry >> 28) & 65535);
    }

    static void
    Unpack(uint32_t bucket, std::vector<uint64_t>& data, std::vector<Term>& out) {
        std::sort(data.begin(), data.end());
        uint64_t begin = 0;
        while (begin < data.size()) {
            const uint32_t high = data[begin] >> 44;
            const auto term = (high << 12) | ((bucket ^ high) & (RADIX - 1));
            uint64_t end = begin + 1;
            while (end < data.size() && (data[end] >> 44) == high) {
                ++end;
            }
            out.push_back({term, static_cast<uint32_t>(end - begin), data.data() + begin});
            begin = end;
        }
    }
};

struct Config {
    uint32_t window_size{8192};
    uint32_t head_size{20506};
    uint32_t middle_end{262144};
    float min_weight{0.038F};
    float tail_threshold{0.045F};
};

struct Hit {
    float score;
    uint32_t row;

    bool
    operator<(const Hit& other) const {
        return score > other.score || (score == other.score && row < other.row);
    }
};

struct Cursor {
    const uint32_t* next;
    const uint32_t* end;
    float scale;
};

struct Run {
    const uint16_t* next;
    const uint16_t* lengths;
    float scale;
    float bias;
};

// All search state belongs to one call. Only the terms present in the query
// need initialized lookup rows.
struct Scratch {
    std::vector<Cursor> heads;
    std::vector<Run> runs;
    std::vector<Hit> hits;
    std::vector<uint32_t> touched;
    std::vector<float> lookup;
};

class Postings {
    static constexpr uint32_t NONE = std::numeric_limits<uint32_t>::max();

    struct Key {
        uint32_t term;
        uint32_t start;
        uint32_t index;
        float scale;
    };
    struct Segment {
        uint32_t start;
        uint32_t size;
        uint32_t tag;
        float scale;
        float bias;
        float tail_scale;
        float tail_bias;
    };

    static uint32_t
    CheckedOffset(uint64_t count) {
        if (count >= NONE) {
            throw std::invalid_argument("sindi_tiered posting offset exceeds 32 bits");
        }
        return static_cast<uint32_t>(count);
    }

    // Retain the head unconditionally. The higher cutoff applies only to
    // postings outside the head.
    static uint32_t
    Retained(const Term& term, uint32_t head, uint32_t floor) {
        uint32_t lo = head;
        uint32_t hi = term.count;
        while (lo < hi) {
            auto mid = lo + (hi - lo) / 2;
            if (Term::Weight(term.entries[mid]) >= floor) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        return lo;
    }

    static uint32_t
    Quantize(uint64_t entry, float bias, float inv, uint32_t levels) {
        const auto diff = Term::Weight(entry) / Term::SCALE - bias;
        return std::min(levels, static_cast<uint32_t>(diff * inv + 0.5F));
    }

public:
    static constexpr uint32_t MAX_ROWS = 1U << 25;

    // Each posting has one owner. High weights are stored with a global row ID,
    // medium weights with a window-local ID, and the rest in a forward row.
    template <unsigned Bits>
    void
    Build(const std::vector<Term>& terms, uint32_t rows, const Config& config) {
        static_assert(Bits == 12 || Bits == 13);
        constexpr uint32_t width = 1U << Bits;
        constexpr uint32_t levels = (1U << (16 - Bits)) - 1;
        windows_ = (rows + width - 1) / width;
        const auto floor = static_cast<uint32_t>(config.tail_threshold * Term::SCALE + 0.5F);
        std::vector<uint32_t> tail_sizes;
        uint64_t high = 0, medium = 0, low = 0;
        keys_.reserve(terms.size() + 1);
        for (const auto& term : terms) {
            const auto* p = term.entries;
            const auto h = std::min(term.count, config.head_size);
            const auto end = Retained(term, h, floor);
            const auto split = std::min(end, config.middle_end);
            const auto scale = Term::Weight(p[0]) / (Term::SCALE * 127);
            keys_.push_back({term.id, CheckedOffset(high), NONE, scale});
            high += h;
            if (split == h) {
                continue;
            }
            const auto min = Term::Weight(p[split - 1]) / Term::SCALE;
            const auto max = Term::Weight(p[h]) / Term::SCALE;
            keys_.back().index = CheckedOffset(segments_.size());
            segments_.push_back(
                {CheckedOffset(medium), split - h, NONE, (max - min) / levels, min, 0, 0});
            medium += split - h;
            if (end > split) {
                if (tail_sizes.size() >= 4096) {
                    throw std::invalid_argument("too many tail terms, increase middle_end");
                }
                auto& segment = segments_.back();
                segment.tag = static_cast<uint32_t>(tail_sizes.size());
                segment.tail_bias = Term::Weight(p[end - 1]) / Term::SCALE;
                segment.tail_scale =
                    (Term::Weight(p[split]) / Term::SCALE - segment.tail_bias) / 15;
                tail_sizes.push_back(end - split);
                low += end - split;
            }
        }
        keys_.push_back({0, CheckedOffset(high), NONE, 0});
        heads_.resize(high);
        middle_.resize(CheckedOffset(medium));
        lengths_.resize(segments_.size() * windows_);
        tail_.resize(CheckedOffset(low));
        if (low > 0) {
            offsets_.resize(rows + 1);
        }
        std::vector<uint32_t> pos(windows_);
        for (uint64_t i = 0; i < terms.size(); ++i) {
            const auto& key = keys_[i];
            const auto* p = terms[i].entries;
            const uint32_t h = keys_[i + 1].start - key.start;
            auto* top = heads_.data() + key.start;
            const float multiplier = 127.0F / Term::Weight(p[0]);
            for (uint32_t j = 0; j < h; ++j) {
                const auto code = static_cast<uint32_t>(Term::Weight(p[j]) * multiplier + 0.5F);
                top[j] = (Term::Row(p[j]) << 7) | std::clamp(code, 1U, 127U);
            }
            std::sort(top, top + h);
            if (key.index == NONE) {
                continue;
            }
            const auto& seg = segments_[key.index];
            auto* counts = lengths_.data() + uint64_t(key.index) * windows_;
            for (uint32_t j = h; j < h + seg.size; ++j) {
                ++counts[Term::Row(p[j]) >> Bits];
            }
            pos[0] = 0;
            for (uint32_t j = 1; j < windows_; ++j) {
                pos[j] = pos[j - 1] + counts[j - 1];
            }
            const float inv = seg.scale > 0 ? 1.0F / seg.scale : 0;
            auto* output = middle_.data() + seg.start;
            for (uint32_t j = h; j < h + seg.size; ++j) {
                auto row = Term::Row(p[j]);
                auto value = Quantize(p[j], seg.bias, inv, levels);
                output[pos[row >> Bits]++] =
                    static_cast<uint16_t>((value << Bits) | (row & (width - 1)));
            }
            if (seg.tag != NONE) {
                for (uint32_t j = 0; j < tail_sizes[seg.tag]; ++j) {
                    ++offsets_[Term::Row(p[config.middle_end + j]) + 1];
                }
            }
        }
        if (!tail_sizes.empty()) {
            BuildTail(terms, config.middle_end, tail_sizes);
        }
    }

    uint64_t
    Bytes() const {
        return keys_.capacity() * sizeof(Key) + segments_.capacity() * sizeof(Segment) +
               (heads_.capacity() + offsets_.capacity()) * sizeof(uint32_t) +
               (middle_.capacity() + lengths_.capacity() + tail_.capacity()) * sizeof(uint16_t);
    }

    template <unsigned Bits, typename Permit>
    void
    Search(const uint32_t* ids,
           const float* weights,
           uint32_t count,
           uint32_t k,
           uint32_t candidates,
           uint64_t limit,
           Permit permit,
           Scratch& work) const {
        constexpr uint32_t width = 1U << Bits;
        constexpr uint32_t mask = width - 1;
        Prepare(ids, weights, count, work);
        if (work.heads.empty()) {
            return;
        }
        auto& hits = work.hits;
        const bool late = !work.touched.empty();
        const auto budget = late ? std::max(k, candidates) : k;
        uint64_t calls = 0;
        float cutoff = 0;
        alignas(64) std::array<float, width> scores;
        alignas(64) std::array<uint16_t, width> active;
        for (uint32_t window = 0; window < windows_ && calls < limit; ++window) {
            const uint64_t end = uint64_t(window + 1) << (Bits + 7);
            uint32_t used = 0;
            for (auto& cursor : work.heads) {
                if (cursor.next == cursor.end || *cursor.next >= end) {
                    continue;
                }
                if (used == 0) {
                    scores.fill(0);
                }
                while (cursor.next != cursor.end && *cursor.next < end) {
                    const auto entry = *cursor.next++;
                    const auto local = (entry >> 7) & mask;
                    if (scores[local] == 0) {
                        active[used++] = static_cast<uint16_t>(local);
                    }
                    scores[local] += cursor.scale * (entry & 127);
                }
            }
            for (auto& run : work.runs) {
                const auto size = run.lengths[window];
                const auto* data = run.next;
                run.next += size;
                if (used == 0) {
                    continue;
                }
                for (uint32_t j = 0; j < size; ++j) {
                    const auto token = data[j];
                    scores[token & mask] += run.bias + (token >> Bits) * run.scale;
                }
            }
            for (uint32_t j = 0; j < used && calls < limit; ++j) {
                const auto local = active[j];
                const auto score = scores[local];
                if (score < cutoff) {
                    continue;
                }
                const uint32_t doc = (window << Bits) + local;
                ++calls;
                if (!permit(doc)) {
                    continue;
                }
                const Hit hit{score, doc};
                if (late) {
                    hits.push_back(hit);
                    if (hits.size() >= 2ULL * budget) {
                        auto pivot = hits.begin() + budget;
                        std::nth_element(hits.begin(), pivot, hits.end());
                        cutoff = pivot->score;
                        hits.resize(budget);
                    }
                } else {
                    if (hits.size() < k) {
                        hits.push_back(hit);
                        std::push_heap(hits.begin(), hits.end());
                    } else if (hit < hits.front()) {
                        std::pop_heap(hits.begin(), hits.end());
                        hits.back() = hit;
                        std::push_heap(hits.begin(), hits.end());
                    }
                    if (hits.size() == k) {
                        cutoff = hits.front().score;
                    }
                }
            }
        }
        if (late) {
            Trim(hits, budget);
            ScoreTail(work);
            Trim(hits, k);
            std::sort(hits.begin(), hits.end());
        } else {
            std::sort_heap(hits.begin(), hits.end());
        }
    }

private:
    static void
    Trim(std::vector<Hit>& hits, uint32_t count) {
        if (hits.size() > count) {
            std::nth_element(hits.begin(), hits.begin() + count, hits.end());
            hits.resize(count);
        }
    }

    void
    BuildTail(const std::vector<Term>& terms, uint32_t split, const std::vector<uint32_t>& sizes) {
        std::partial_sum(offsets_.begin(), offsets_.end(), offsets_.begin());
        auto next = offsets_;
        for (uint64_t i = 0; i < terms.size(); ++i) {
            auto index = keys_[i].index;
            if (index == NONE || segments_[index].tag == NONE) {
                continue;
            }
            const auto& seg = segments_[index];
            const float inv = seg.tail_scale > 0 ? 1.0F / seg.tail_scale : 0;
            auto* p = terms[i].entries + split;
            for (uint32_t j = 0; j < sizes[seg.tag]; ++j) {
                auto code = Quantize(p[j], seg.tail_bias, inv, 15);
                tail_[next[Term::Row(p[j])]++] = static_cast<uint16_t>((seg.tag << 4) | code);
            }
        }
    }

    void
    Prepare(const uint32_t* terms, const float* weights, uint32_t count, Scratch& work) const {
        work.heads.clear();
        work.runs.clear();
        work.hits.clear();
        for (auto base : work.touched) {
            std::fill_n(work.lookup.data() + base, 16, 0.0F);
        }
        work.touched.clear();
        for (uint32_t j = 0; j < count; ++j) {
            const float w = weights[j];
            if (w == 0) {
                continue;
            }
            auto it = std::lower_bound(
                keys_.begin(), keys_.end() - 1, terms[j], [](const Key& key, uint32_t id) {
                    return key.term < id;
                });
            if (it == keys_.end() - 1 || it->term != terms[j]) {
                continue;
            }
            const auto gain = it->scale * w;
            // Zero also marks an unseen row. Do not enqueue an underflowed contribution.
            if (gain == 0) {
                continue;
            }
            work.heads.push_back(
                {heads_.data() + it->start, heads_.data() + (it + 1)->start, gain});
            if (it->index == NONE) {
                continue;
            }
            const auto& seg = segments_[it->index];
            work.runs.push_back({middle_.data() + seg.start,
                                 lengths_.data() + uint64_t(it->index) * windows_,
                                 seg.scale * w,
                                 seg.bias * w});
            if (seg.tag != NONE) {
                if (work.lookup.empty()) {
                    work.lookup.resize(1U << 16);
                }
                auto base = seg.tag << 4;
                work.touched.push_back(base);
                for (uint32_t code = 0; code < 16; ++code) {
                    work.lookup[base + code] = w * (seg.tail_bias + code * seg.tail_scale);
                }
            }
        }
    }

    void
    ScoreTail(Scratch& work) const {
        for (auto& hit : work.hits) {
            float delta = 0;
            for (auto i = offsets_[hit.row]; i < offsets_[hit.row + 1]; ++i) {
                delta += work.lookup[tail_[i]];
            }
            hit.score += delta;
        }
    }

    uint32_t windows_{0};
    std::vector<Key> keys_;
    std::vector<Segment> segments_;
    std::vector<uint32_t> heads_;
    std::vector<uint16_t> middle_;
    std::vector<uint16_t> lengths_;
    std::vector<uint32_t> offsets_;
    std::vector<uint16_t> tail_;
};
}  // namespace vsag::tiered
