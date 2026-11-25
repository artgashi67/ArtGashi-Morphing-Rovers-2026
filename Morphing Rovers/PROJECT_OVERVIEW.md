# Morphing Rovers: project overview

This project optimizes a simulated rover for ESA's **SpOC 2: Morphing Rovers** challenge. A candidate must drive toward a sample on each of 30 predefined missions: five scenarios on each of six terrain maps. It can steer and request a change between four forms. The optimization changes the rover's saved numerical description, then measures how the resulting rover behaves in the original simulator.

The selected candidate achieves **mean fitness 2.071405 and collects 28 of 30 samples**. Lower fitness is better. Independent evaluations reproduce its scenario scores and routes exactly. A comparison using the learned controller achieves **2.089808, also with 28 collections**.

The project targets a fitness of at most 2.10 and collection on all 30 missions. The fitness threshold is achieved. Map 2 / Scenario 1 and Map 3 / Scenario 3 remain unsuccessful, giving a collection rate of 93.3%. Evaluation uses the 30 predefined benchmark missions; performance on unseen terrain has not been measured.

The [presentation guide](PRESENTATION_GUIDE.md) gives a short technical walkthrough. [solution/README.md](solution/README.md) provides execution commands, and [Functions at a glance](solution/docs/FUNCTIONS_AT_A_GLANCE.md) describes the implementation. The source separates candidate encoding, simulation, optimization, evaluation and reporting.

## 1. What is being optimized?

The challenge represents a rover as a **chromosome**: a flat array of 19,133 numbers. Here, chromosome means a candidate solution, not a biological model. It contains:

| Part | Values | Purpose |
|---|---:|---|
| Four form masks | 484 | Four arrays of 11 × 11 values that affect movement speed on terrain |
| Controller parameters | 18,642 | Neural-network weights and biases |
| Configuration codes | 7 | Two pooling choices and five activation choices |
| Total | 19,133 | One complete saved rover |

`Rover(chromosome)` decodes those numbers into masks and a controller. `rover.chromosome` performs the reverse conversion. Saving the vector as a NumPy `.npy` file preserves the numbers needed to reconstruct the rover. The binary file is the result; the accompanying JSON, CSV and route files explain how it was measured.

Validation checks the numerical bounds, integer configuration codes and an exact decode/export round trip. These checks detect indexing and serialization errors before simulation.

## 2. How the simulator works

Each mission supplies a starting position, a target sample and a map. The simulator resets position, heading, form, morph cooldown and recurrent memory before that mission. Resetting prevents the previous journey from influencing the next one.

At a simulation step, the rover receives two useful terrain views. The controller's landscape input is **89 × 89**. The form-matching input is a rotated **11 × 11** patch centered on the rover. The small patch describes local terrain relative to its center and orientation.

The controller also receives nine state values: previous speed efficiency, normalized morph cooldown, normalized target-angle error, relative target distance, normalized heading, and four values encoding the current mode as one-hot. The original controller additionally accepts a 40-value hidden state, which carries information between steps.

The controller returns a morph request, a steering command and a new hidden state. A positive morph request permits the simulator to choose the currently fastest form when cooldown allows. The controller does not directly output a form number. `get_best_mode()` compares the four masks against the current local patch.

Movement is limited to **11 pixels per step**, multiplied by a terrain-dependent speed factor. Turning is limited to **π/4 radians, or 45 degrees, per step**. Each mission lasts at most 500 steps, and the sample-collection radius is six pixels. The legal region also excludes a border of 52 pixels.

Order matters: the step's movement uses the existing heading and the form whose speed was calculated before the form update. The steering and morph decisions affect subsequent movement. A steering rule that assumes an instantaneous turn can therefore behave differently from what its author expects. Border checks also matter near samples: reaching a nearby coordinate is insufficient if the rover has already left the allowed area.

## 3. What the fitness means

The challenge score rewards reaching the sample quickly and penalizes unsuccessful journeys using their remaining distance. The overall fitness is the mean of the 30 scenario scores. Results record both fitness and collection count because they measure different aspects of performance.

The search ranks candidates by **collection count first, then mean fitness**. This prioritizes successful missions while improving speed among candidates with equal collection counts. Both measurements are reported in the results.

Verification reconstructs collection and scenario fitness from the saved native trajectories, then compares them with the recorded results. This makes the final evidence inspectable without rerunning optimization.

## 4. The original neural controller

The provided network combines terrain processing, state processing and memory. Its terrain branch applies convolution, nonlinear activations and pooling, then flattens the resulting features into a dense layer. The state branch transforms the nine state values. Later dense layers combine those branches with recurrent input and produce two commands.

A convolution learns a small filter that is applied at many terrain positions. Pooling reduces spatial size by summarizing nearby values. A dense layer combines all values in its input vector through weights and biases. Nonlinear activations allow several layers to represent relationships that a single linear transformation cannot represent. Recurrence allows a later decision to depend on information carried from an earlier step.

Experiments investigated controlled parameter changes and supervised fitting to commands from a rule-based reference controller. These tests distinguish prediction accuracy from closed-loop performance. Lower training error sometimes produced worse trajectories because a changed controller visited different states from those represented in its training examples.

The final selection therefore came from full native missions, not training loss alone. The learned network remains a documented comparison; it is not the controller used by the selected final rover.

## 5. The final steering controller

The selected solution encodes an understandable feedback rule **inside the allowed neural network**. It needs no external function to override controller decisions during evaluation.

Let `e` be the smallest signed angular difference between the target direction and current heading. Define `z = e / π`. The base feedback wiring produces:

```text
base_steering = clip(4*z - 0.03, -1, 1)
```

The final Differential Evolution candidate adjusts that output with a gain and a small bias:

```text
steering = clip(g * base_steering + b, -1, 1)
g ≈ 0.9327416
b ≈ 0.000986014
```

`clip` keeps the command within the permitted range. The simulator converts the command into a turn of at most 45 degrees. When the rover points toward the sample, the angular error is small. A larger signed error requests a stronger turn in the corresponding direction. The bias and gain were selected by measured mission performance; they are not universal physical constants.

This wiring zeros the CNN and recurrent contributions to steering and passes the angle-error state through selected channels. The original network is still constructed and called normally, and the result is still a valid native chromosome. The morph command remains positive, allowing the simulator's usual best-form selection whenever cooldown permits. Terrain remains important through mask matching and movement speed.

## 6. Improving the four masks

A mask is not a rendered mechanical rover body. In this challenge, it is an 11 × 11 numerical form used in the official terrain-similarity calculation. Shape agreement and magnitude agreement affect a speed factor. A mask can be useful on one terrain patch and poor on another; increasing every value does not guarantee faster journeys.

Early experiments scaled masks and compared terrain-patch matches. These were cheap diagnostics, but a better average local match sometimes worsened full mission fitness. Changed speed altered where the rover arrived on the next step, which changed later terrain, turns and form decisions.

The later spatial fitting stage sampled complete start-to-target routes, including terrain beyond where failed journeys had stopped. It optimized estimated travel time using the relationship **time = distance / speed**. This gives slow sections more importance than a simple arithmetic mean of speeds. The fitting also included penalties for deadline overruns, damage to protected cases and excessive departure from the original masks.

Adam updated the 484 mask values against that differentiable approximation. Approximate route schedules were refreshed to account for changes in the preferred forms and cooldown behavior. The resulting masks were proposals, not final evidence: complete simulator runs determined whether to retain them.

## 7. Differential Evolution: the main final algorithm

The final cloud search used **DE/rand/1/bin**, an evolutionary optimization algorithm. It searched a compact set of coordinates rather than perturbing all 19,133 numbers independently:

- Four mask scale coordinates.
- Four blend amounts between existing masks and terrain-derived prototypes.
- A steering-output gain and bias.
- A morph-output threshold for the learned controller. The constant-output feedback controller has ten effective coordinates because this threshold cannot create state-dependent behavior there.

The population contains multiple possible settings. For a parent candidate, the algorithm chooses three different population members and constructs a donor using their numerical differences. Binomial crossover combines donor coordinates with the parent, with at least one donor coordinate forced into the trial. Coordinates are repaired to their allowed bounds.

The trial runs all 30 actual missions. It replaces its parent if it has a better collection-first rank. Replacement is deferred until the generation finishes, so every trial in that generation uses the same previous population. The original source candidate is included as an initial population member.

The completed Kaggle comparison ran two controller families, each with population 12 and eight generations: **12 initial evaluations + 8 × 12 trials = 108 objective calls per family**. Selected improvements received independent all-scenario confirmation. This is why the final score represents a measured native rover rather than an estimate from a frozen route or teacher.

![Recorded search progress](solution/artifacts/optimization_progress.png)

The feedback controller improved from 2.138100 to 2.071405 in the same evaluation environment, a reduction of approximately 3.12%. Both selected controllers collected 28 samples.

## 8. Reproducibility and stopping

Optimization ran on Kaggle CPU. Evaluation uses a wall-clock budget checked during controller calls. Completed cases are saved separately, allowing compatible interrupted runs to resume.

The DE checkpoint stores population, scores, generation, pending proposal and random-generator state. Input hashes, source-code hashes, data hashes and runtime versions guard against accidentally resuming a different experiment. A seed makes random proposals repeatable under compatible conditions; it does not make all library versions produce identical physical trajectories.

The result package includes the selected chromosome, 30 scenario scores, recorded routes, an independent repeat and figures. `check` validates saved evidence, `evaluate` runs missions, and `plot` renders the recorded routes. `import` validates completed search results before selecting a candidate.

The reported measurements use PyTorch 2.11 CPU and NumPy 2.1.3. Runtime versions, input hashes and selected search parameters are recorded with the results. Numerical differences between library versions can affect fresh trajectories, so comparisons use the same evaluation environment.

## 9. Main work completed

- Decoded the chromosome, network layers, recurrent state and simulation dynamics.
- Built repeatable evaluations, parameter experiments and candidate save/load checks.
- Compared rule-based steering and imitation learning on complete missions.
- Diagnosed trajectory, cooldown, speed, mask-use and missed-sample behavior.
- Fitted masks using complete spatial routes and estimated travel time.
- Encoded an explicit steering controller in the original allowed network.
- Applied resumable Differential Evolution to joint mask and steering adjustments.
- Compared controller families on Kaggle and verified the selected saved rover.
- Produced a reproducible result package with code, measurements and documentation.

Sources and implementation credits are listed in [Attribution](solution/docs/ATTRIBUTION.md).
