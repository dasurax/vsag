# SINDI Tiered (experimental)

`sindi_tiered` is a build-once, in-memory index for non-negative sparse inner products.
It exposes `Build` and single-query `KnnSearch`, including ID filters. It does not implement
updates, range search or persistence. The existing SINDI indexes keep their current layouts.

## Example

```json
{
  "dtype": "sparse",
  "metric_type": "ip",
  "dim": 1024,
  "index_param": {
    "head_size": 20506,
    "middle_end": 262144,
    "window_size": 8192,
    "min_weight": 0.038,
    "tail_threshold": 0.045
  }
}
```

Pass the build JSON to `vsag::Factory::CreateIndex("sindi_tiered", build_json)`.
Use the following search JSON to bound the shortlist and the number of filter calls.

```json
{"sindi_tiered": {"n_candidate": 1800, "filter_callback_limit": 200000}}
```

## Layout and constraints

For each term, document weights are sorted in descending order. The first `head_size`
postings seed candidates. Up to rank `middle_end`, additional postings contribute to
window-local scores. The remaining contributions live in compact forward rows.
The search thread adds them for the best accepted candidates and returns approximate
distances of `1 - inner product`. There is no background reader or disk rerank.

- The example shows the build defaults. Require `0 < head_size < middle_end`.
  `window_size` can be 4096 or 8192. Both cutoffs are absolute and depend on the
  scale of document weights. `min_weight` applies to all postings, `tail_threshold`
  applies outside the head and must be at least `min_weight`. For small indexes,
  lower the two rank boundaries to exercise all three tiers.
- Use unique document labels and unique term IDs per row. IDs can be unsorted.
  Weights must be finite and non-negative. Document weights use 12 fractional bits
  during construction and must be at most 65535/4096. Values rounding to zero are
  discarded. Empty and unmatched queries return no hits.
- The packed layout supports up to 2^25 rows, 32-bit posting offsets per tier and
  4096 distinct forward terms. Increase `middle_end` if the forward vocabulary
  exceeds the limit. Construction uses additional space proportional to the input.
- `n_candidate` defaults to 1800 and is raised to at least `k`. The default
  `filter_callback_limit` of 0 is unlimited. A positive limit can reduce the number
  of returned hits. The callback receives external labels.
