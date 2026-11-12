---
type: experiment
tags: [rovers/experiment]
method: Direct chromosome-compatible input scaling before the merged Sigmoid
kind: Actual saved-network journeys; no training
scope: Two scales and 60 fresh scenario evaluations
platform: Local CPU
status: complete
outcome: Scale 0.9 collects 21 samples at fitness 3.159890; retain separate 3.087070 fitness winner
---

# 40 - Test scales before the merged Sigmoid

[[00 - Start here|Project home]] · [[39 - Trace similar features through the controller]]

## Question

The previous trace found saturation where terrain and state contributions enter
Sigmoid. Does reducing the size of those contributions improve actual driving?
Combine the cheap export/forward checks and complete journey test in one run.

## What changed

The original merged calculation is:

```python
merged = lin2(terrain_features) + lin3(state_features)
activated = sigmoid(merged)
```

Multiplying `lin2.weight`, `lin3.weight` and `lin3.bias` by the same scale makes
this approximately `sigmoid(scale * merged)` (apart from float32 rounding).
`lin2` has no bias. Test **0.9** and **0.5**, each from the same unmodified
3.087070 / 17 starting candidate. Do not apply the second scale to the first.

There are 11,880 changed stored values, controlled by **one scalar choice** per
candidate: 10,240 terrain weights, 1,600 state weights and 40 state biases.
The masks, activation codes, lin4, recurrence and output weights are fixed.
Their activations and morph commands can still change because earlier inputs
change. No teacher override or gradient training is used.

## Results

| Saved NN | Mean fitness (lower is better) | Samples collected |
|---|---|---|
| Starting fitness winner | 3.087070 | 17/30 |
| Existing higher-collection alternative | 3.139301 | 19/30 |
| Scale 0.9 | **3.159890** | **21/30** |
| Scale 0.5 | 3.898870 | 18/30 |

Scale 0.9 improves 17 case fitness values and worsens
13 compared with the starting network. Collections gained
(map, scenario): **[(1, 2), (1, 4), (5, 4), (6, 1), (6, 4)]**. Collections lost: **[(3, 1)]**.
Collections are not the only term in fitness: time and failed journeys also
matter, so collecting more samples can coexist with a slightly worse mean score.

On the **same ten deliberately selected observations** from the trace, merged
Sigmoid low-slope units decrease from **58% → 54.25% → 36%** as scale changes
from 1 to 0.9 to 0.5. These ten snapshots are not the earlier 90-snapshot reference
sample and not a population estimate. Low slope means at most 5% of Sigmoid's
maximum derivative. The stronger reduction has worse overall fitness: less
saturation by itself is not an objective to optimize.

## Decision and limits

Preserve **3.087070 / 17** as the challenge-fitness winner. Save **3.159890 / 21**
as the new collection alternative; retain the earlier **3.139301 / 19** too.
The 0.5 candidate is retained as evidence but does not win either criterion.

This is an actual exported NN result, unlike an external teacher-steering test.
Each saved/reloaded candidate drove all 30 scenarios with its own evolving
memory. Existing reference scores were reused after matching source hashes,
candidate identity and library versions. All tests use known scenarios, so this
does not establish performance on unseen maps or prove saturation caused errors.

A reasonable next small step is testing a few nearby scales around 0.9, comparing
both fitness and collections. Do not assume a smooth score curve or launch a
large training sweep based only on this result. That follow-up has not run.

## Checks and files

- Unit scale preserves the source chromosome and saved features exactly.
- Candidate bounds, fixed masks/codes and exact export/import pass.
- Native forwards match the explicit calculations for all ten fixed observations.
- Maximum scale-0.9 logit discrepancy is 0.000003815 (float32 rounding).
- All 60 route-derived scores and collection flags match the evaluator; maximum
  score discrepancy is below 0.0000005.
- The independent route checker initially used movement count instead of the
  simulator's zero-based timestep. It was corrected; all 30 completed 0.9
  journeys were reused, with no candidate or simulation changes.
- Runner: `searches/predictive/test_merged_sigmoid_scales.py`.
- Run: `results/predictive/merged_sigmoid_scales_20261111_172834_700308Z/`.
- Collection candidate: `best_collection_candidate.npy` (same as `scale_0.9/candidate.npy`).
- Fitness candidate: `best_candidate.npy` (unchanged source).
- `--resume FOLDER` reuses completed cases in the same environment.
- [[merged_sigmoid_scales_summary.json|Numerical summary]] · [[merged_sigmoid_scales_verification.json|Verification and scenario changes]].

![[merged_sigmoid_scales.png]]

Follow-up: [[41 - Test nearby scales around 0.9]].
