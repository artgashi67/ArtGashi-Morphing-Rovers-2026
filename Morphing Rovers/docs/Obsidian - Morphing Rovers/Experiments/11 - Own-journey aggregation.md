---
type: experiment
tags: [rovers/experiment]
method: Dataset aggregation and additional output-layer training
kind: Learning experiment
scope: All 30 scenarios
platform: Local
status: completed
outcome: Improved student fitness
baseline_fitness: 6.251583214600881
best_fitness: 5.10611590941747
date: 2026-11-04
---

# 11 - Own-journey aggregation

[[00 - Start here|Project home]] · [[Experiment register.base|Experiment table]]

## Question
Can we improve the student by including examples of situations caused by its own
actions, then training the steering output again?

## Method
1. Load the 100-epoch student from [[10 - All-scenario imitation]].
2. Let that student drive all 30 scenarios; record teacher suggestions as labels.
3. Append the new examples to the original dataset in matching feature/target order.
4. Train from the student's existing weights for 100 additional epochs with Adam,
   learning rate 0.001. Earlier layers and masks stay fixed.
5. Export, reload, and compare 30 fresh journeys with the starting student's
   collection journeys, both evaluated locally.

## Dataset
| Source | Examples |
|---|---:|
| Original baseline journeys | 10,628 |
| Starting student's journeys | 12,114 |
| Combined | 22,742 |

Combined features have shape `(22742, 40)`; targets have shape `(22742,)`.
Each example has equal weight in the loss, so longer journeys contribute more examples.

## Results
| Measure | Starting student | Updated student |
|---|---:|---:|
| Local mean fitness | 6.251583 | 5.106116 |
| Samples collected | 5/30 | 7/30 |
| Turn MAE on combined examples | 24.71 degrees | 23.29 degrees |

18 scenarios improved, 11 worsened, and 1 was unchanged. Runtime: 1.35 minutes.
Map 4, Scenario 5 improved from 36.798950 to 1.552113.

The starting student's Kaggle score was 6.257537. This experiment compares both
students locally; it does not count that platform difference as an improvement.

## Decision and limits
Accept the updated student for this comparison. Keep the trial and selected best
candidate in the experiment folder.

This round adds data AND training updates. It does not isolate the effect of the
new data from the effect of additional training. It also evaluates the same
challenge scenarios rather than unseen maps.

The combined-example MAE is measured on a different dataset from the 17.49-degree
figure in Experiment 10; those figures should not be compared directly.

## Code and evidence
- Script: `searches/predictive/train_predictive_own_journeys.py`
- Result folder: `results/predictive/predictive_own_journeys_20261104_165430_794422Z/`
- [[own_journeys_summary.json|Saved summary]]
- [[own_journeys_scores.csv|Per-scenario scores]]

The script currently starts from the fixed 100-epoch Kaggle student. Rerunning it
repeats this round; it does not automatically advance to another aggregation round.

## Connections
[[Training on the students own journeys]] · [[Imitation learning and loss]] ·
[[Why small changes can cause large score changes]]
