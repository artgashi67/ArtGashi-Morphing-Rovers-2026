---
type: experiment
tags: [rovers/experiment]
method: Supervised output-layer training for 1000 epochs
kind: Learning experiment
scope: All 30 scenarios
platform: Kaggle
status: completed
outcome: Best tested network in local comparison
baseline_fitness: 6.639924112955729
best_fitness: 4.999582775433859
date: 2026-11-04
---

# 12 - Thousand-epoch imitation

[[00 - Start here|Project home]] · [[Experiment register.base|Experiment table]]

## Question
Does longer output-layer training produce a better candidate than the earlier
100-epoch run?

## Settings
The all-scenario Kaggle cell uses `--epochs 1000` instead of `--epochs 100`.
Adam learning rate 0.001; CPU threads 1; train the steering output row only.
Training starts from the original fixed baseline, rather than continuing the
100-epoch student's optimizer state.

## Kaggle results
| Measure | Baseline | Trained student |
|---|---:|---:|
| Mean fitness | 6.639924 | 4.999583 |
| Samples collected | 2/30 | 8/30 |
| Command MSE on this run's examples | 0.923523 | 0.216337 |
| Mean turn difference from teacher | 40.08 degrees | 13.67 degrees |

23 scenarios improved and 7 worsened. The run accepted the trained candidate.
Fitness decreased by approximately 24.7 percent relative to this run's baseline.
This percentage is not a direct increase in speed.

## Dataset control
The run regenerated its examples. It collected **10,629**, versus **10,628** in
[[10 - All-scenario imitation]], and its baseline score differs slightly.
Therefore the comparison does not hold the exact training dataset fixed.
For a stricter epoch-count experiment, reuse one saved `training_examples.npz`.

## Compare both candidates locally
Both saved candidates were evaluated on all 30 scenarios under the same local
settings: PyTorch 2.14.1+cpu, NumPy 2.5.4, one CPU thread.

| Candidate | Local fitness | Samples collected |
|---|---:|---:|
| This 1,000-epoch student | 5.005036 | 8/30 |
| [[11 - Own-journey aggregation|Own-journey aggregation student]] | 5.106116 | 7/30 |

The 1,000-epoch student is the better current saved-network starting point.
The direct teacher's 2.361953 remains a separate diagnostic result, not a trained
network score.

## Remaining weakness
Map 4, Scenario 2 worsened from 9.565919 to 27.046247 on Kaggle and changed from
collection to failure. A lower overall score still leaves individual failures.

## Suggested next step
Collect examples from this stronger student's own journeys and compare another
aggregation round. Do not assume the two improvements automatically combine.

## Code and evidence
- Script: `searches/predictive/train_predictive_all_scenarios.py`, called with 1,000 epochs.
- Imported run: `results/kaggle/predictive_all_20261104_163141_181959/`.
- Local comparison: `results/predictive/predictive_comparison_20261104_170536_364443Z/`.
- [[thousand_epoch_summary.json|Kaggle summary]]
- [[thousand_epoch_scores.csv|Kaggle scenario scores]]
- [[predictive_candidate_comparison.json|Local comparison summary]]

## Connections
[[Imitation learning and loss]] · [[Fitness and fair comparisons]] ·
[[Training on the students own journeys]]
