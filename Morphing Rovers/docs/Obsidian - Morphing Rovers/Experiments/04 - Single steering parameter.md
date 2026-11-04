---
type: "experiment"
tags: ["rovers/experiment"]
status: "completed"
method: "Single-parameter changes"
kind: "Network search"
scope: "All 30 scenarios"
platform: "Local"
outcome: "Kept baseline"
baseline_fitness: 6.649377346038818
best_fitness: 6.649377346038818
---

# 04 - Single steering parameter

[[00 - Start here|Project home]] · [[Experiment register.base|Experiment table]]



- Baseline fitness: 6.649377346038818
- Seed: 44
- Trials: 10
- Mutation standard deviation: 0.01
- Eligible parameters: 40 steering weights and 1 steering bias
- Actual selections: 10 weights; steering bias was not selected
- Accepted improvements: 0
- Final best: unchanged baseline

### Conclusion
Restricting mutations to individual steering parameters did not
find an improvement in this batch. This does not establish optimality.

### Next method
Paired coordinate search: compare positive and negative changes
to the same parameter before changing direction or step size.

## Connections
The steering parameters are output weight row 1 and output bias 1. See [[Chromosome and output layer]].

**Next:** [[05 - Paired steering-bias search]].
