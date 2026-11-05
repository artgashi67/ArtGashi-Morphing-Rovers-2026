---
type: experiment
tags: [rovers/experiment]
method: Three-rate own-journey training comparison
kind: Learning comparison
scope: All 30 scenarios
platform: Kaggle
status: completed
outcome: Learning rate 0.0001 improves fitness and collections
baseline_fitness: 3.5567068537076314
best_fitness: 3.3808900276819864
---

# 15 - Learning rate comparison

[[00 - Start here|Project home]] · [[Experiment register.base|Experiment table]]

## Question
Does changing Adam's learning rate improve the next own-journey training round?

## Settings
- Start from the **3.556707** network from [[13 - Compare longer training and own journeys]].
- Keep 23,655 old examples and collect 11,891 new teacher-labeled student examples.
- Train on the same combined **35,546 examples** for each trial.
- Each rate starts from an independent copy of the same weights, with a fresh Adam optimizer.
- Train for **1,000 additional full-batch epochs** per rate.
- Train only the steering output's 40 weights and one bias. Earlier layers, masks, mode output, and configuration stay fixed.
- Evaluate new journeys on all 30 challenge scenarios. These are the same challenge scenarios, not unseen validation maps.

## Results
Lower fitness is better.

| Starting point / learning rate | Fitness | Samples collected | Combined command MSE |
|---|---:|---:|---:|
| Starting network | 3.556707 | 15/30 | 0.319689 |
| **0.0001** | **3.380890** | **18/30** | 0.309261 |
| 0.0003 | 4.503270 | 16/30 | 0.298710 |
| 0.001 — previous Round 2 | 3.764608 | 15/30 | 0.282014 |
| 0.003 | 4.205053 | 14/30 | 0.270900 |

The previous 0.001 trial was a separate Kaggle job, but inspection confirmed
that its starting candidate, new examples, and combined examples are all
**byte-for-byte identical** to this job. Both used 1,000 additional epochs,
the same training helper, and the same reported PyTorch/NumPy versions.
It is therefore a useful fourth-rate comparison; it was not rerun here.

The winner improves average fitness by **4.94%** and collects three more samples.
It improves 15 scenario scores, worsens 14, and leaves one unchanged.

## What this teaches us
The smallest tested learning rate wins this round. A smaller learning rate scales
down Adam's parameter updates; it does not change the teacher or the examples.
Its smaller changes may preserve useful driving behavior while adjusting steering.
That is an interpretation of the result, not proof of the exact cause.

The 0.003 trial copies the recorded teacher commands most closely, yet drives
worse than 0.0001. Training loss measures command errors on saved examples;
mission fitness measures the complete journey that the updated network creates.
New commands change later positions, terrain views, and recurrent states.

This does **not** establish that smaller rates always win or that 0.0001 is optimal.

## Decision
Keep the **0.0001 candidate: 3.380890, 18/30 samples** as the current best tested
saved network. Retain the previous checkpoints and all trial reports.

The direct teacher's local score of 2.361953 / 27 collections remains a separate
diagnostic, not a score achieved by this exported network.

## Evidence and saved files
- Imported run: `results/kaggle/learning_rate_comparison_20261104_185320_475817Z/`
- Winner: `best_candidate.npy`, identical to `lr_0_0001/trained_candidate.npy`.
- Matching accumulated examples: `training_examples.npz` in the run root.
- [[learning_rate_summary.json|Kaggle summary]]
- [[learning_rate_scores.csv|Rate comparison]]
- [[learning_rate_scenarios.csv|All scenario scores]]
- [[learning_rate_verification.json|Artifact verification]]

Saved artifacts passed score/count checks, exact chromosome round-trip, and checks
that masks, earlier layers, mode output, and configuration remain unchanged.
Full simulator evaluations were not rerun locally.

Script: `searches/predictive/compare_predictive_learning_rates.py`.

[[14 - Own Journey Round 2]] · [[Imitation learning and loss]] · [[Fitness and fair comparisons]]
