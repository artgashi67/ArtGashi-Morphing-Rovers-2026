---
type: experiment
tags: [rovers/experiment]
method: Another dataset-aggregation round
kind: Learning experiment
scope: All 30 scenarios
platform: Kaggle
status: completed
outcome: Rejected trial; retained starting student
baseline_fitness: 3.5567068537076314
best_fitness: 3.5567068537076314
---

# 14 - Own Journey Round 2

[[00 - Start here|Project home]] · [[Experiment register.base|Experiment table]]

## Question
Does another own-journey training round improve the 3.556707 winner from
[[13 - Compare longer training and own journeys]]?

## Method
1. Load that winning candidate and all 23,655 accumulated examples.
2. Let the winner drive all 30 scenarios. Record teacher suggestions without
   replacing the student's commands.
3. Append the new examples to the existing examples in matching feature/target order.
4. Start from the winner's weights and train the steering output for 1,000
   additional epochs, using a fresh Adam optimizer with learning rate 0.001.
5. Export and reload the trial, then evaluate 30 fresh journeys.
6. Compare against the starting student's scores collected in this same run.
   Retain the starting student if the trial does not improve average fitness.

Earlier layers and rover masks stay fixed. Stored features can therefore be
reused across these aggregation rounds.

## Expected inputs
- Candidate: the verified root `best_candidate.npy` from the winning comparison.
- Retained examples: its matching root `training_examples.npz`, shape `(23655, 40)`.
- The starting score is remeasured; the old Kaggle score is a reference.

## Results
| Measure | Starting student | Trial |
|---|---:|---:|
| Mean fitness | 3.556707 | 3.764608 |
| Samples collected | 15/30 | 15/30 |
| Turn MAE on combined examples | 20.03 degrees | 18.58 degrees |

The trial worsened average fitness by approximately 5.85 percent despite
improving 17 individual scenarios; 13 worsened. Reject the trial.
The best-candidate file correctly retains the starting student.

Retained examples: 23,655. New examples: 11,891. Combined: 35,546.

## Important regressions
| Scenario | Starting fitness | Trial fitness | Outcome |
|---|---:|---:|---|
| Map 4, Scenario 5 | 1.951227 | 9.268331 | Both collected; trial took much longer |
| Map 3, Scenario 2 | 5.430575 | 9.183472 | Collection became failure |
| Map 5, Scenario 4 | 3.363648 | 6.621923 | Collection became failure |

New collections in Map 6, scenarios 2 and 4, kept the overall collection count
at 15. An unchanged count does not mean unchanged successful scenarios.

## Copying diagnostic
Recomputed copying errors separately on the two saved example groups:

| Mean turn difference from teacher | Before | After |
|---|---:|---:|
| Older 23,655 examples | 17.93 degrees | 16.93 degrees |
| New 11,891 examples | 24.21 degrees | 21.87 degrees |

Average copying improved on both sets. This does not support a blanket claim
that the trial simply forgot the older examples. It also does not rule out
regressions at particular critical states.

The training objective averages per-example steering errors, while mission
fitness evaluates complete journeys. Weight changes can improve average copying
yet change routes and cause costly timing or collection outcomes.

These results do not establish that learning rate 0.001 is too large. The
separate [[15 - Learning rate comparison]] tests other rates.

- [x] Attach the new dataset before saving the Kaggle version.
- [x] Run the full notebook using CPU.
- [x] Import its results ZIP and compare mission fitness and sample collection.

## Files
- Training script: `searches/predictive/train_predictive_own_journeys.py`
- Kaggle upload: `kaggle/packages/rover_own_journey_round2.zip`
- Notebook: `docs/kaggle/kaggle_own_journey_round2.ipynb`
- Plain cell: `docs/kaggle/kaggle_own_journey_round2_cell.py`

Results include starting, trial, and best candidates; new and accumulated
examples; per-scenario scores; and a summary.

- Imported run: `results/kaggle/own_journey_round2_20261104_175433_239828Z/`.
- [[own_journey_round2_summary.json|Saved summary]]
- [[own_journey_round2_scores.csv|Per-scenario scores]]
- [[own_journey_round2_copying.json|Separate old/new copying diagnostic]]

## Interpretation limits
The new round adds examples and training updates. It does not isolate their
individual effects. Evaluation uses the same challenge scenarios, not unseen maps.

[[Training on the students own journeys]] · [[Imitation learning and loss]]
