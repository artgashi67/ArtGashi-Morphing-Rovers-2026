---
type: experiment
tags: [rovers/experiment]
method: Four-step teacher labels on NN journeys; steering-output-only Adam update
kind: Imitation learning
scope: All 30 known challenge scenarios
platform: Local CPU
status: complete
outcome: "Fitness winner unchanged at 3.087070 / 17; new higher-collection alternative 3.139301 / 19"
---

# 31 - Learn four-step teacher steering on NN journeys

[[00 - Start here|Project home]] · [[30 - Teacher steering recovers a lost NN collection]]

## Result

Neither trained checkpoint beats the starting NN's full fitness of 3.087070. Keep its 17-collection checkpoint. Separately preserve update 100: **3.139301 / 19 collections**. It recovers Map 1, Scenario 2 and improves on the earlier 3.350656 / 19-collection NN by 6.31% in fitness. This is a useful higher-collection alternative, while 3.087070 remains the fitness winner.

| Checkpoint | Raw copying MSE | Turn MAE | Full NN fitness ↓ | Samples |
|---|---|---|---|---|
| Starting NN | 0.510965 | 27.25° | 3.087070 | 17/30 |
| 25 | 0.507959 | 27.19° | 3.627810 | 17/30 |
| 100 | 0.505604 | 27.13° | 3.139301 | 19/30 |

Fit metrics describe fixed recorded states; journey metrics describe fresh NN
rollouts. The checkpoint decision uses full fitness, not copying loss. Collection
counts remain visible because a lower mean score need not collect more samples.

## What we did

1. Hold the current NN's masks and all earlier network parameters fixed.
2. Let that NN drive all 30 scenarios. At each call, ask the four-step teacher
   for a recommended turn, but leave the NN's executed action unchanged.
3. Reuse the previously verified 500 examples from Map 1, Scenario 2. Collect
   the other 29 cases once. This yields **11,229 examples**.
4. Optimize only the final steering row: 40 weights and one bias. Fit the raw
   linear prediction to normalized teacher commands using Adam at learning rate
   **0.0001**, with each scenario given equal total weight.
5. Save exports after 25 and 100 full-batch updates. Test each exported candidate
   on all 30 complete journeys with no teacher steering override.

No older direct-teacher labels are mixed into this dataset. The four-step
planner supplies targets, not gradients; backpropagation differentiates the
final linear prediction with respect to its 41 trainable numbers.

## Why this is a limited first training experiment

Earlier layers and recurrence stay frozen, so we can train cheaply from their
40 saved features. The final steering function remains linear in those features.
It may be unable to express all of the planner's terrain-dependent choices.
Changing actions also changes the positions and recurrent states encountered
during a new journey. These are reasons to evaluate actual rollouts; they do
not by themselves establish the cause of any score change in this run.

All 30 cases supply labels and take part in checkpoint selection. These are
known challenge scenarios, not an independent unseen-map validation set.

## Files and explanation

- Runner: `searches/predictive/train_four_step_steering.py`.
- Method guide: `docs/guides/four_step_steering_training.md`.
- Run: `results/predictive/four_step_steering_20261106_144038_138607Z/`.
- `cases/`: scenario checkpoints, labels, measurements and provenance.
- `training_examples.npz`: features `(N,40)`, teacher targets `(N,)`, recorded
  NN commands `(N,)`, and case IDs `(N,)`.
- `training_history.csv`: copying-error measurements.
- `epoch_025/`, `epoch_100/`: candidate, fit statistics, actual NN scores/routes.
- `best_candidate.npy`: retained lowest-fitness candidate, including the baseline.
- `best_collection_candidate.npy`: update 100, retained separately for its 19 collections.
- `scenario_comparison.csv`: per-case fitness and collection changes.
- [[four_step_training_summary.json|Result summary]] · [[four_step_training_verification.json|Verification]] · [[four_step_collection_summary.json|Collection provenance]].

`collect()` records and joins the examples. `train()` updates the 41 numbers.
`export()` verifies the allowed parameter changes. `evaluate()` tests complete
NN journeys. A plain-language walkthrough is in the method guide.

## Checks

- Newly observed NN routes exactly reproduce their saved source journeys.
- Saved features reproduce source NN commands within 0.000001073.
- All masks, other weights, morph-output row and architecture genes are fixed.
- Both candidate chromosomes round-trip exactly through `Rover`.
- All 60 evaluated trial scores reconstruct from their saved trajectories.
- The retained file matches the full-fitness checkpoint decision.
- Completed collection/evaluation cases are reusable on resume.

![[four_step_training.png]]

The earlier 3.350656 / 19-collection checkpoint and teacher references remain
preserved. This experiment does not change the teacher planning algorithm.
