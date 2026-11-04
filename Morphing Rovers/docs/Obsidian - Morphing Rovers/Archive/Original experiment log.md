# Morphing Rovers — Search Experiment 02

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
# Experiment 03 — Multi-seed Output-layer Search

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
# Diagnostic — Sensitivity to One Hidden Bias

## Change
Subtract 0.00001 from lin4.bias[0].
Compare against the fixed baseline on Map 4, scenarios 4 and 5.

## Findings
- Scenario 4: both designs fail within 500 steps.
  Final distance increases from 264.65 to 610.60.
- Scenario 5: baseline collects the sample at step 399.
  Its final distance is 3.95, within the collection radius of 6.
- Modified scenario 5 never gets closer than 88.43 and
  finishes after 500 steps without collecting the sample.

## Interpretation
A tiny change to one hidden-layer bias can disrupt a successful
journey. The aggregate deterioration is concentrated in particular
scenarios rather than being uniform.

The measurements support time-limit failures in these modified
journeys. The trajectory image alone did not establish a boundary exit.

## Limitation
This tests one bias and one mutation. It does not show that all
hidden-bias optimisation is ineffective.

## Next Experiment
Test mutations to one output-layer parameter at a time.


## Steering-only Single-parameter Search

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


# Experiment — Paired Steering-Bias Search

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
- Saved file: results/best_steering_coordinate.npy

## Conclusion
None of these steering-bias changes improved the candidate.
Smaller perturbations did not consistently give smaller score changes.
This does not establish local or global optimality.

## Next Direction
Investigate rover-form optimisation while initially fixing
the controller parameters.

# Experiment — Mode 1 Scaled by 4.75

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
- results/mode1_scale_4_75.npy
- results/mode1_scale_4_75.json

## Next step
Compare per-scenario mission scores before further mask tuning.

# Experiment — Differential Evolution of Four Mask Scales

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

# Predictive steering — teacher validated

The teacher predicts the rover’s next position using its current
heading and speed, then calculates a turn toward the sample.

Testing across all 30 scenarios:
- Baseline fitness: 6.649377
- Direct teacher fitness: 2.361953
- Samples collected: increased from 2/30 to 27/30
- Fitness improved in every scenario.

This tests the steering rule directly.
The next goal is to teach the prescribed neural network to
produce similarly useful steering commands.