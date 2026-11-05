---
type: "experiment"
tags: ["rovers/experiment"]
status: "completed"
method: "Mask scaling"
kind: "Mask search"
scope: "All 30 scenarios"
platform: "Local"
outcome: "Rejected modified mask"
baseline_fitness: 6.649377346038818
best_fitness: 6.649377346038818
---

# 06 - Scaling one rover mask

[[00 - Start here|Project home]] · [[Experiment register.base|Experiment table]]

## Change
Multiply mode 1's mask by 4.75.
Keep other masks and controller parameters unchanged.
Candidate passes the challenge bounds check.

## Fixed-patch screen
120 patches: 30 starting positions × 4 headings.
Metric: average fastest available mode efficiency.

- Baseline: 0.672454
- Modified: 0.681033
- Screening result: improved

## Full mission evaluation
Lower fitness is better.

- Baseline: 6.649377346038818
- Modified: 9.029211044311523
- Decision: reject; retain baseline

## Conclusion
Improved matching on sampled patches did not translate into
better journeys. The screen omits important simulation dynamics
and must not substitute for mission fitness.

The precise causes of deterioration remain unconfirmed.

## Files
- results/masks/mode1_scale_4_75.npy
- results/masks/mode1_scale_4_75.json

## Next step
Compare per-scenario mission scores before further mask tuning.

## Connections
This illustrates [[Fitness and fair comparisons#A convenient metric can disagree with the goal]]. Better patch matching did not mean better journeys.

**Next:** [[07 - Differential evolution of mask scales]].
