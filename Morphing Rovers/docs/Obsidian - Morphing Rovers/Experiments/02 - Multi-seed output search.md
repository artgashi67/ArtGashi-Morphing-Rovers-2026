---
type: "experiment"
tags: ["rovers/experiment"]
status: "completed"
method: "Multi-seed hill climbing"
kind: "Network search"
scope: "All 30 scenarios"
platform: "Kaggle"
outcome: "Kept baseline"
baseline_fitness: 6.641084671020508
best_fitness: 6.641084671020508
---

# 02 - Multi-seed output search

[[00 - Start here|Project home]] · [[Experiment register.base|Experiment table]]

## Question
Can further random mutations to the output layer improve our saved baseline?

## Settings
- Algorithm: random hill climbing
- Parameters changed: 80 output weights and 2 output biases
- Mutation distribution: normal, mean 0, standard deviation 0.01
- Seeds: 44–53
- Independent runs: 10
- Trials per run: 10
- Every run starts from the same fixed baseline
- Evaluation: all 30 scenarios
- Platform: Kaggle

## Results
- Kaggle baseline fitness: 6.641084671020508
- Total proposed candidates: 100
- Accepted candidates: 0
- Best proposed fitness: approximately 7.164477
- Every run retained the baseline
- Lower fitness is better

## Interpretation
This configuration found no improvement within 100 trials.

Changing all 82 parameters simultaneously at this mutation size
may disrupt useful behaviour. This is a hypothesis to test.

The results do not prove that the baseline is optimal or that
output-layer optimisation cannot improve it.

There is no winning seed: all runs finished tied.

## Reproducibility Issue
The baseline scored 6.649377346038818 locally but
6.641084671020508 on Kaggle.

This difference must not be counted as an optimisation improvement.
Its cause is unconfirmed. Compare baseline-file hashes and
software versions before directly combining results.

## Next Steps
- [x] Preserve Kaggle output files.
- [x] Check the baseline/environment discrepancy.
- [x] Compare mutations to only the 40 lin4 biases.
- [x] Separately investigate smaller output-layer mutations.

## Connections
Compare scores within one environment: [[Fitness and fair comparisons]]. The cause of the local/Kaggle difference remains unconfirmed.

**Next:** [[03 - Hidden-bias sensitivity]].
