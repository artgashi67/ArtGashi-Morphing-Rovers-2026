---
type: "experiment"
tags: ["rovers/experiment"]
status: "completed"
method: "Differential evolution"
kind: "Mask search"
scope: "All 30 scenarios"
platform: "Kaggle"
outcome: "Kept baseline"
baseline_fitness: 6.641084671020508
best_fitness: 6.641084671020508
---

# 07 - Differential evolution of mask scales

[[00 - Start here|Project home]] · [[Experiment register.base|Experiment table]]

## Setup
- Fixed controller and baseline mask patterns
- Four variables: one multiplier per mask
- Scale bounds: 0.8–1.2
- Population: 8
- Generations: 5
- Seed: 44
- Objective: full mission fitness across all 30 scenarios
- Platform: Kaggle

## Results
- Evaluations: 48, including the baseline
- Runtime: 17.61 minutes
- Baseline fitness: 6.641084671020508
- Final best: unchanged baseline
- Best non-baseline fitness: 6.895686626434326
- Winning scales: [1, 1, 1, 1]
- Saved winner file matches the baseline exactly

## Interpretation
No improvement within this search range and budget.
The run ended at its generation limit, not because of a crash.
This does not prove optimality or rule out other DE configurations.

## Connections
This search changes four scale factors rather than the 484 individual mask pixels. Its conclusion is limited to the chosen representation, range, and budget.

**Next:** [[08 - Single-scenario imitation]].
