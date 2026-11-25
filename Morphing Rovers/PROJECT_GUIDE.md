# Project guide

This guide explains the project and how to demonstrate it. The main result is **mean fitness 2.071405 with 28 of 30 samples collected**. Lower fitness is better.

## 1. Problem and objective

ESA's Morphing Rovers challenge asks a simulated rover to reach a sample across different terrain. There are six maps and five scenarios per map, giving 30 missions. The rover can steer and change between four forms. Terrain affects its movement speed, and changing form has a cooldown.

The project objective was to improve the saved rover using optimization algorithms. The target was a mean fitness at most 2.10 and all 30 samples collected. The final rover reaches the score threshold, while two missions remain unsuccessful.

## 2. Representing a candidate

A candidate is one flat array, called a chromosome, containing **19,133 numbers**:

- **484 values:** four form masks, each 11 × 11.
- **18,642 values:** neural-network weights and biases.
- **7 values:** pooling and activation choices.

The supplied simulator reconstructs the rover from this array. Optimization changes its values, while the simulator measures the resulting journeys. The final `.npy` file stores the selected candidate.

A mask is a numerical form used to calculate terrain suitability. It is not a detailed mechanical model of a physical rover. The simulator compares masks with a local terrain patch to determine speed.

## 3. Steering and mask fitting

The selected controller implements a simple feedback rule inside the permitted neural network. Its input is the signed angular error between the current heading and the target direction:

```text
z = angular_error / π
base_command = clip(4*z - 0.03, -1, 1)
steering = clip(g*base_command + b, -1, 1)
```

Differential Evolution selected approximately `g = 0.932742` and `b = 0.000986`. A larger angular error produces a stronger turn. The simulator limits each turn to 45 degrees. The selected wiring uses zero CNN and recurrent contributions to steering; it retains the original network architecture and saved-candidate format.

Mask fitting addressed speed. A high average speed factor alone can hide slow sections, so the fitting objective estimated **travel time as distance divided by speed**. Complete sampled routes included terrain beyond where failed journeys stopped. Adam adjusted mask values against this approximation. Full simulator evaluations then determined whether the proposed masks improved the actual result.

![The four selected form masks](solution/artifacts/masks.png)

## 4. Main algorithm: Differential Evolution

The final search used **DE/rand/1/bin** to adjust mask scales, blends with terrain prototypes, and steering parameters jointly. The learned-controller comparison also allowed a morph-output threshold adjustment. The feedback controller has a constant positive morph request, so that threshold is inactive for its search.

Instead of searching all 19,133 values independently, DE searches this smaller set of coordinates. Each population member describes one set of adjustments.

```text
Initialize 12 population members, including the unchanged source.
Evaluate each member on all 30 missions.

For each of 8 generations:
    For each parent:
        Choose three distinct other members: a, b, c.
        donor = a + 0.8 * (b - c)
        Repair coordinates to their allowed bounds.
        Cross donor coordinates with the parent at probability 0.7.
        Force at least one donor coordinate into the trial.
        Evaluate the trial on all 30 missions.
        Keep the better candidate by rank (-collections, mean_fitness).
    Commit replacements after the generation finishes.
```

The ranking prioritizes collecting more samples before lowering mean fitness. Each controller family used **12 + 8 × 12 = 108 objective evaluations**. Two families therefore required **216 all-mission objective evaluations**, followed by independent confirmations of the selected leaders.

## 5. Results and demonstration

| Controller family | Starting fitness | Selected fitness | Samples |
|---|---:|---:|---:|
| Feedback steering | 2.138100 | **2.071405** | **28/30** |
| Learned neural network | 2.173071 | 2.089808 | 28/30 |

The selected feedback rover improved fitness by approximately **3.12%** against its source measured in the same Kaggle environment. Both selected candidates have independent repeats with identical scenario scores and routes. Different search seeds mean this comparison does not isolate controller type statistically.

![Recorded improvement during Differential Evolution](solution/artifacts/optimization_progress.png)

For the demonstration, show the search-progress chart and saved trajectory figures, then run this from the project directory using the configured Python environment:

```powershell
python -m solution.run check
```

This checks the saved candidate and verification evidence without launching missions. For the same check plus opening the route, mask and optimization figures, open `solution/run.py` and click VS Code's Run Python File button, or run `python -m solution.run demo`. If figures need regenerating, `python -m solution.run plot` uses saved routes and opens the plots.

To run the simulation from the project folder:

```powershell
python -m solution.run evaluate --seconds 180
```

It runs the final candidate on all 30 missions with a three-minute time limit and saves completed missions for resuming with the same command. This is separate from displaying the saved Kaggle result; runtime library differences can affect the measured score.

![Recorded trajectories across the 30 missions](solution/artifacts/trajectories.png)

## 6. Limitations and conclusions

**Map 2 / Scenario 1 and Map 3 / Scenario 3 remain unsuccessful.** The score threshold is achieved, but the original combined goal of 30 collections is not. Optimization used the known challenge scenarios, so these measurements do not establish generalization to unseen terrain or prove global optimality.

The main contribution is a complete optimization process: a valid candidate representation, feedback control, travel-time-based mask proposals, population-based search, and independent verification using the supplied simulator.

## 7. Short answers for discussion

- **Why Differential Evolution?** It searches continuous parameters using measured fitness and does not require derivatives through the simulator.
- **Why not backpropagate the final score directly?** Form selection, cooldown, collection checks and stopping conditions make the native simulator unsuitable for ordinary end-to-end gradient training. Gradients were useful for the differentiable mask approximation, while DE evaluated actual journeys.
- **Why are CNN and recurrent contributions zero in the selected controller?** Explicit angle-error feedback performed better in this completed comparison. This does not imply those network components are generally unnecessary.
- **Why only 28 samples?** Two missions still fail under the simulator's limits. Lower mean fitness alone does not guarantee collection in every case.
- **What does a mask represent?** An 11 × 11 numerical form compared with local terrain to calculate movement efficiency.

Challenge materials, external reference ideas, authorship and development assistance are recorded in [Attribution](solution/docs/ATTRIBUTION.md).
