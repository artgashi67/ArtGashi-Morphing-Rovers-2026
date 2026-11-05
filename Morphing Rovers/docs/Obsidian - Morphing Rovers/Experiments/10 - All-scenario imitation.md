---
type: "experiment"
tags: ["rovers/experiment"]
method: "Supervised output-layer training"
kind: "Learning experiment"
scope: "All 30 scenarios"
platform: "Kaggle"
status: "completed"
outcome: "Improved fitness by 5.8 percent"
baseline_fitness: 6.641084710756938
best_fitness: 6.257537456353505
---

# 10 - All-scenario imitation

[[00 - Start here|Project home]] · [[Experiment register.base|Experiment table]]


## Question
Does output-layer training using examples from all 30 baseline journeys improve
actual rover fitness?

## Method
1. Loop through each map and each of its five scenarios.
2. Set `target_position` inside the inner loop: each scenario has its own target.
3. Run the baseline and record the output layer's 40 features and the teacher's
   suggested steering at each step.
4. After both loops, train one output layer on all the examples together.
5. Export and reload the candidate.
6. Run 30 fresh journeys, comparing against the baseline in the same environment.

## Settings
- Adam, learning rate 0.001, 100 epochs.
- CPU threads: 1.
- Train only the output layer's steering row.
- Keep masks and earlier network layers unchanged.

> [!success] Kaggle result received
> Fitness improved by approximately 5.8 percent. The trained network collected
> 5 samples versus the baseline's 2. The run accepted the trained candidate.

## Results
| Measure | Baseline | Trained network |
|---|---|---|
| Mean fitness | 6.641085 | 6.257537 |
| Samples collected | 2/30 | 5/30 |
| Command MSE on training examples | 0.924014 | 0.324642 |
| Mean absolute turn difference from teacher | 40.11 degrees | 17.49 degrees |

10,628 examples; 100 epochs; total run time approximately 1.21 minutes.
Environment: PyTorch 2.11.0+cpu, NumPy 2.1.3.

- [x] Record the Kaggle summary and scores.
- [x] Check samples collected and per-scenario results.
- [x] Compare against the baseline from that same Kaggle run.
- [x] Confirm that the run accepted the trained candidate based on average fitness.

## Where the gains went
22 scenarios improved and 8 worsened. Two large regressions were:

| Scenario | Baseline | Trained |
|---|---:|---:|
| Map 4, Scenario 2 | 9.565919 | 20.209686 |
| Map 4, Scenario 5 | 17.649740 | 36.799065 |

The second of these changed from successful collection to a miss.

## Output-fit diagnostic
The output layer is linear in the 40 fixed features. A direct least-squares fit
to the same recorded examples achieved clamped command MSE 0.129218 and mean
absolute turn difference 9.84 degrees, versus the trained network's 17.49 degrees.
All fitted parameters were within the allowed bounds.

This shows room to improve copying with the same features. It has not been
evaluated on fresh journeys and does not establish improved mission fitness.

Suggested next controlled test: increase training from 100 to 1,000 epochs while
keeping the data, learning rate, and trainable parameters fixed. Then compare
actual journeys, not only loss.

The linear-fit diagnostic used NumPy's
[least-squares solver](https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html).

## Interpretation limits
Fresh journeys use the same challenge scenarios that provided training examples.
This does not measure performance on unseen maps.

The direct teacher's 2.361953 is a diagnostic reference, not a guaranteed score
the network can reach.

## Code and outputs
- Script: `searches/predictive/train_predictive_all_scenarios.py`
- Upload: `kaggle/packages/rover_predictive_kaggle.zip`
- Outputs: `summary.json`, `scenario_scores.csv`, `trained_candidate.npy`,
  `best_candidate.npy`, `training_examples.npz`.
- Imported results: `results/kaggle/predictive_all_20261103_184009_769715/`.
- [[all_scenario_training_summary.json|Saved Kaggle summary]]
- [[all_scenario_training_scores.csv|Saved per-scenario scores]]
- [[all_scenario_linear_fit_diagnostic.json|Saved output-fit diagnostic]]

## Connections
Teacher tested in [[09 - Predictive teacher validation]].
If learning still struggles, investigate [[Training on the students own journeys]].
