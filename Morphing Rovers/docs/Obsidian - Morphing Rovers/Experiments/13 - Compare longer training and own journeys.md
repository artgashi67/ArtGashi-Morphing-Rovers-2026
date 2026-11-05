---
type: experiment
tags: [rovers/experiment]
method: Two independent additional-training methods
kind: Learning comparison
scope: All 30 scenarios
platform: Kaggle
status: completed
outcome: Own-journey training won
baseline_fitness: 5.020301047960917
best_fitness: 3.5567068537076314
---

# 13 - Compare longer training and own journeys

[[00 - Start here|Project home]] · [[Experiment register.base|Experiment table]]

## Question
Starting from our best 1,000-epoch student, which helps more: additional training
on existing examples, or additional training after adding its own journey examples?

## Common starting point
Both methods start independently from the exact same saved student in
[[12 - Thousand-epoch imitation]]. The second method does not inherit the first
method's newly trained weights.

## Methods
| Method | Dataset | Additional epochs |
|---|---|---:|
| A - longer training | Existing 10,629 examples | 1,000 |
| B - own journeys | Existing examples plus newly recorded student examples | 1,000 |

The student drives during collection; the teacher only supplies labels.
Both methods use fresh Adam optimizers, learning rate 0.001, one CPU thread,
and train only steering output parameters.

Each full-batch epoch performs one optimizer step. The step counts match, but
Method B processes more examples per step; this is not equal runtime or equal data.

## Comparison
The starting student is evaluated during collection. Each updated candidate then
runs fresh journeys on the same 30 scenarios in the same Kaggle environment.
Compare fitness and sample collections. Copying metrics are also reported on
common old and new example sets.

If neither beats the starting student, retain the starting student.

## Full Kaggle results
| Candidate | Mean fitness | Samples collected |
|---|---:|---:|
| Starting student, reevaluated in this run | 5.020301 | 8/30 |
| A - longer training on old examples | 8.740842 | 4/30 |
| B - own-journey training | 3.556707 | 15/30 |

Method B improved 22 scenarios and worsened 8. Its fitness was 29.15 percent
lower than the starting student's score in this same run. This is not a direct
percentage increase in speed.

Method A improved 8 scenarios and worsened 22. Its trial was rejected and its
branch's best-candidate file correctly retained the starting student.

Method B used 10,629 existing examples plus 13,026 new examples, totaling 23,655.
Total job time was approximately 1.83 minutes.

## Copying vs actual performance
Both methods were measured on the same two example sets after training:

| Mean turn difference from teacher | A - longer training | B - own journeys |
|---|---:|---:|
| Original examples | 10.39 degrees | 13.60 degrees |
| Newly recorded student examples | 29.72 degrees | 21.47 degrees |

A copied the original examples more closely but drove worse. B handled the
newly recorded situations better and achieved better mission fitness. This
supports training on situations the student actually encounters; it does not
establish that dataset shift is the only remaining cause of failure.

## Decision and verification
Accept Method B as our best tested network so far on Kaggle.
The root `best_candidate.npy` matches Method B's trained candidate, and the root
`training_examples.npz` contains its combined dataset.

Verified all 30 scores, collection counts, old/new example pairing, preserved
masks and earlier layers, and exact export/rebuild of the winning candidate.

- [x] Run the full Kaggle comparison.
- [x] Import its summary and per-scenario scores.
- [x] Choose the best candidate using mission fitness.

## Next experiment
Collect another batch of teacher-labeled journeys driven by this 3.556707
student, retain the accumulated examples, and test another aggregation round.
Improvement is not guaranteed; compare with this same starting student afresh.

## Files
- Script: `searches/predictive/compare_predictive_training.py`
- Kaggle upload: `kaggle/packages/rover_predictive_comparison.zip`
- Notebook: `docs/kaggle/kaggle_predictive_comparison.ipynb`
- Plain pasteable cell: `docs/kaggle/kaggle_predictive_comparison_cell.py`

The job executes both methods sequentially and creates one downloadable result ZIP.

- Imported results: `results/kaggle/predictive_comparison_20261104_173509_155046Z/`.
- Winning candidate and cumulative examples are in the root of that folder.
- [[two_method_comparison_summary.json|Saved summary]]
- [[two_method_comparison_scores.csv|All 30 comparisons]]

## Connections
[[11 - Own-journey aggregation]] · [[Imitation learning and loss]] ·
[[Training on the students own journeys]]
