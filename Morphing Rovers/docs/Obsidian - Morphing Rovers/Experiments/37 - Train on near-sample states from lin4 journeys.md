---
type: experiment
tags: [rovers/experiment]
method: Matched old-only continuation versus 50/50 old and near-sample own-journey loss
kind: One-round targeted example aggregation
scope: 30 known challenge cases; new near examples from 22 cases
platform: Local CPU
status: complete
outcome: Mixture improves collector to 3.235728 / 17 and beats old-only 3.503135 / 13; prior global checkpoints retained
---

# 37 - Train on near-sample states from lin4 journeys

[[00 - Start here|Project home]] · [[36 - Inspect a near-miss collection after lin4 training]]

## Result

| Candidate | Full NN fitness ↓ | Samples |
|---|---|---|
| Fitness incumbent | 3.087070 | 17/30 |
| 19-sample incumbent | 3.139301 | 19/30 |
| lin4 collector | 3.467306 | 15/30 |
| Old-only continuation | 3.503135 | 13/30 |
| 50/50 near mixture | 3.235728 | 17/30 |

The near-sample mixture improves the failed lin4 collector and beats the matched
old-only continuation. The earlier **3.087070 / 17** and **3.139301 / 19** files
still win the overall fitness and collection choices, so they remain retained.

The extra data helped this particular continuation; this is not a new overall
best result or evidence that arbitrary additional rounds always help.

## Did it recover the inspected failure?

Map 3, Scenario 5 previously failed after 500 steps, with fitness 11.406169.

| New continuation | Scenario fitness ↓ | Steps | Collected |
|---|---|---|---|
| Old-only continuation | 5.973286151885986 | 308 | True |
| 50/50 near mixture | 4.903153419494629 | 253 | True |

Both continuations recover this case, so its recovery alone cannot be attributed
to the new examples. The mixture's better all-case fitness and collection count
versus the equal-update control are the relevant comparison.

## What we collected

- Let the fixed 3.467306 / 15 lin4 network drive its own paths and generate memory.
- Observe four-step teacher recommendations only when distance is **at most 44
  map units**, equivalent to four maximum-length movements. Advice is not applied.
- New dataset: **675 examples from 22 scenarios**. Old dataset: **11,229 examples**.
- Reuse 64 already verified near-miss examples from Map 3, Scenario 5; reconstruct
  their lin4 inputs and verify recorded commands/features.
- Observe 21 other eligible cases; verify their actual NN paths and scores match
  saved collector results. Eight cases never enter this distance and add no new labels.

## What training changed

Both arms start from independent copies of the same lin4 collector, use a fresh
Adam optimizer at **0.0001**, and make **100 additional updates**. Only lin4 and
the steering row can change: **1,681 trainable parameters**. Preserve masks,
activation codes, recurrent weights, earlier layers and morph-output weights.

The control trains on old observations only. The mixture gives **50% of its
loss to old observations and 50% to the new near observations**. Within each
group, represented scenarios have equal total weight, then their steps are
averaged. A long looping case does not dominate by producing more examples.

Training recalculates features through lin4; it uses fixed recorded memory
inputs from the original and collector journeys. This is still one-step training,
not backpropagation through time. Newly generated memory can differ on evaluation.
Teacher-conditioning morph-request signs remain unchanged on recorded observations.

## Evaluation and limits

Save and reload each new candidate, then drive all 30 complete NN journeys with
no teacher overrides. Reuse existing reference scores in the same source and
library environment. Both old/near copying metrics reproduce from exported weights,
and all 60 new scores and collection flags reconstruct from their saved routes.

The same known challenge cases supply examples and selection. This is not an
unseen-map validation result. No subsequent rounds, learning-rate changes or
additional parameter groups were tested. Keep the useful evidence without
overwriting existing champions.

## Files

- Runner: `searches/predictive/train_near_sample_journeys.py`.
- Walkthrough: `docs/guides/near_sample_journeys.md`.
- Run: `results/predictive/near_sample_journeys_20261110_174915_074232Z/`.
- `cases/`: scenario checkpoints, examples and provenance.
- `near_examples.npz`: joined lin4 inputs, recurrence, labels and collector features.
- Each method folder: candidate, training history, fit metrics, full NN routes/scores.
- `comparison.csv`, `scenario_comparison.csv`: full and case-by-case results.
- `best_candidate.npy`, `best_collection_candidate.npy`: copies of the retained incumbents.
- [[near_sample_training_summary.json|Summary]] · [[near_sample_training_verification.json|Verification]] · [[near_sample_collection_summary.json|Collection provenance]].

![[near_sample_training.png]]
