---
type: experiment
tags: [rovers/experiment]
method: Matched ordinary versus 3x approach-example weighting on the 0.95 rover
kind: Supervised steering training and actual saved-network evaluation
scope: 30 observed source journeys and 60 trained-network evaluations
platform: Local CPU
status: complete
outcome: Ordinary 3.601783 / 15 and weighted 3.891836 / 17 both lose to working 3.099549 / 20; neither learns the verified approach turn
---

# 46 - Compare ordinary and stronger approach weighting

[[00 - Start here|Project home]] · [[45 - Recover collection with one corrected approach turn]] · [[Imitation learning and loss]]

## Question

A single external correction rescued Map 6 Scenario 3. Can the network learn
that behaviour if final-approach mistakes have more influence on training?
Compare ordinary training (A) and 3x relative approach weighting (B).

## Controlled comparison

Both runs start from the same **0.95 working candidate, 3.099549 / 20** and use
the same **11,192 observations** from its own unchanged journeys. Of these,
**752** have distance before movement at most **44 units**, across **23 cases**.
All 30 observed paths exactly reproduce the saved working routes.

Both use the same target rule: direct geometric aim from the predicted reached
position when within 44 units; existing four-step terrain-aware advice farther
away. Labels are observed while the source NN drives. The movement-395 example's
features, state, memory and target match the verified correction exactly.

Only the **40 steering-output weights and one bias** train. Masks, hidden and
recurrent weights, activation choices and morph-output row remain fixed.
Both use **100 full-batch Adam updates at learning rate 0.0001**, fitting raw
steering mean squared error. Predicted commands are clipped for reporting and
actual use, as in the controller.

Each scenario contributes a total loss weight of 1/30 in both runs. In A,
examples within that scenario have equal weights. In B, each near example has
three times the relative weight of a far example; weights are then normalized
within the scenario. This preserves scenario balance and overall loss scale.
The total loss weight on near examples rises from **7.07% to 17.07%**.

## Fixed-observation learning result

| Measurement | Before training | A: ordinary | B: near x3 |
|---|---|---|---|
| Common raw steering MSE | 0.490621 | 0.483514 | 0.483575 |
| Common turn MAE | 26.853° | 26.674° | 26.670° |
| Near turn MAE | **27.784°** | 28.117° | 27.971° |
| Turn at recorded movement 395 | -4.529° | -1.810° | -2.589° |
| Error against the successful -41.760° turn | **37.231°** | 39.951° | 39.171° |

The larger approach weight brings B closer to the successful turn than A, but
both move farther from that target than the starting NN. Both also have worse
near-example MAE than the starting NN, despite reducing overall raw MSE.
The common metrics use the same evaluation weights for both fits; their own
weighted training objectives should not be compared as identical quantities.

This probe holds the recorded source observation and memory fixed. It is
separate from steering on a new journey, whose earlier decisions can change
the physical state and memory encountered later.

## Actual saved-network journeys

| Candidate | Mean fitness (lower is better) | Collections | Map 6 Scenario 3 |
|---|---|---|---|
| Working 0.95 | **3.099549** | **20/30** | Missed |
| A: ordinary training | 3.601783 | 15/30 | Missed; fitness 2.771879 |
| B: near x3 training | 3.891836 | 17/30 | Missed; fitness 3.016333 |

B collects two more samples than A but has worse challenge fitness. Both lose
to the working candidate on both metrics. The separate original fitness winner
**3.087070 / 17** and collection choice **3.159890 / 21** remain retained.

## Decision and interpretation

Keep the working candidate and existing winners. These two output-only fits
did not teach the verified correction or improve complete journeys.

Increasing an example's loss weight increases its influence on the average
objective; it does not force its prediction to become correct. Here the optimizer
adjusted shared steering weights across many observations and reduced average
raw error while that critical prediction worsened.

This experiment does not distinguish limited optimization, limitations of the
fixed 40 features and linear output, or limitations of these labels and weights.
It rejects this specific 100-update comparison. It does not establish that the
teacher correction is ineffective: experiment 45 already demonstrated recovery
when it was executed. Further increases in penalty or changes to hidden layers
would require their own controlled test.

All examples and evaluations use the 30 known scenarios; this is not validation
on unseen maps. The new dataset can be reused for follow-up analysis without
repeating this collection.

## Verification and files

Both exports pass bounds, parameter-scope and exact chromosome round-trip
checks. Exactly the steering row changes; native controller calls on the
recorded correction inputs reproduce the fitted probe predictions. Features
and the morph output at those fixed inputs remain exact. All 60 new route-derived
scores and collection flags match. Loss-weight checks confirm equal case totals
and the 3:1 near/far ratio. Dataset and source hashes are recorded.

- Runner: `searches/predictive/compare_approach_weighting.py`.
- Run: `results/predictive/approach_weighting_20261112_155222_045021Z/`.
- `cases/`: checkpointed source observations and reproduction metadata.
- `training_examples.npz`: shared features, targets, source commands, distances,
  near flags, states, input memories, positions, headings and case IDs.
- `ordinary/` and `near_x3/`: candidates, weights, history, fit metrics and
  complete journey scores/routes. Both trained candidates remain as evidence.
- `best_candidate.npy` and `best_collection_candidate.npy` reproduce the
  existing winners; the working baseline file remains unchanged.
- `--resume FOLDER` reuses completed collection and evaluations with the same settings.
- [[approach_weighting_summary.json|Full results]] · [[approach_weighting_verification.json|Fairness, native probe and scope checks]].

![[approach_weighting.png]]
