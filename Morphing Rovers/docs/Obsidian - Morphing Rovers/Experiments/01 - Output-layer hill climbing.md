---
type: "experiment"
tags: ["rovers/experiment"]
status: "completed"
method: "Random hill climbing"
kind: "Network search"
scope: "All 30 scenarios"
platform: "Local"
outcome: "Improved baseline"
baseline_fitness: 7.431548118591309
best_fitness: 6.649377346038818
---

# 01 - Output-layer hill climbing

[[00 - Start here|Project home]] · [[Experiment register.base|Experiment table]]

## Goal

Improve the rover controller by changing only its **output-layer weights and biases**, while keeping the rest of the network and all four rover forms unchanged.

## Method: Random Hill Climbing

For each trial:

1. Construct a rover from the **current best candidate**.
2. Add small random changes to its output-layer parameters.
3. Evaluate the trial across **all 30 scenarios**.
4. Keep it only if its average fitness is lower.
5. Save the current best candidate.

> [!info] What “better” means  
> Lower fitness is better. Fitness combines travel time and remaining distance to the sample, so a percentage reduction in fitness does **not** directly equal the same percentage improvement in speed.

## Settings

|Setting|Value|
|---|---|
|Random seed|`43`|
|Mutation distribution|Normal, centred at `0`|
|Mutation standard deviation|`0.01`|
|Number of trials|`10`|
|Parameters changed|`80` output weights + `2` output biases|
|Evaluation scenarios|`6` maps × `5` scenarios = `30`|

The standard deviation controls the **typical size** of changes. It is not a strict maximum.

## Results

**Starting fitness:** `7.431548118591309`

|Trial|Trial fitness|Decision|
|---|---|---|
|1|**6.649377**|Accept|
|2|8.261452|Reject|
|3|8.990930|Reject|
|4|7.859582|Reject|
|5|8.179926|Reject|
|6|8.068531|Reject|
|7|7.039192|Reject|
|8|8.214116|Reject|
|9|7.571485|Reject|
|10|7.954915|Reject|

**Final fitness:** `6.649377346038818`

- Approximately **10.5% lower** than this batch’s starting fitness.
- Approximately **16.2% lower** than ESA’s example fitness of `7.9318928718566895`.
- **One of ten trials was accepted.**

## Interpretation

Trial 1 improved the candidate. Every subsequent trial started from that accepted design, but none improved it further.

Trial 7 beat the batch’s starting score, but was still rejected because it did not beat the **current best score**.

> [!important] What this establishes  
> Random changes to just the output layer can improve the supplied controller on the 30 evaluation scenarios. These ten trials do not prove that the controller is optimal, that the search has plateaued, or that it will perform equally well on unfamiliar scenarios.

## Saved Candidate Verification

The best design was saved to:

```
best_candidate.npy
```

Running `check_best.py` loaded that file and evaluated it again.

```
Best score reported during search: 6.649377346038818
Score after saving and loading:    6.649377346038818
```

**The saved candidate successfully reproduced the reported result.**

## Next Steps

- [x] Save experiment settings and results automatically.
- [x] Save and restore the random generator’s state.
- [x] Continue searching from the verified best candidate.
- [x] Inspect individual scenario scores and trajectories to understand the improvement.

## Connections
These 82 parameters are explained in [[Chromosome and output layer]]. The candidate became our verified saved-network baseline.

**Next:** [[02 - Multi-seed output search]].
