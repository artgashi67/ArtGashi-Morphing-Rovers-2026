---
type: "experiment"
tags: ["rovers/experiment"]
status: "completed"
method: "Paired coordinate tests"
kind: "Network search"
scope: "All 30 scenarios"
platform: "Local"
outcome: "Kept baseline"
baseline_fitness: 6.649377346038818
best_fitness: 6.649377346038818
---

# 05 - Paired steering-bias search

[[00 - Start here|Project home]] · [[Experiment register.base|Experiment table]]

## Method
Change only output.bias[1] from the fixed baseline.
Test both signs at magnitudes 0.001, 0.0001, and 0.00001.
Both trials in each pair start from the same unchanged candidate.

## Results
Baseline fitness: 6.649377346

| Magnitude | Positive | Negative |
|---|---:|---:|
| 0.001 | 7.966008 | 7.841749 |
| 0.0001 | 7.238074 | 8.257605 |
| 0.00001 | 7.426560 | 7.694949 |

- Accepted changes: 0 of 6
- Final fitness: unchanged
- Total runtime: 3.68 minutes
- Saved file: results/output/best_steering_coordinate.npy

## Conclusion
None of these steering-bias changes improved the candidate.
Smaller perturbations did not consistently give smaller score changes.
This does not establish local or global optimality.

## Next Direction
Investigate rover-form optimisation while initially fixing
the controller parameters.

## Connections
See [[Why small changes can cause large score changes]]. These six unsuccessful tests do not establish optimality.

**Next:** [[06 - Scaling one rover mask]].
