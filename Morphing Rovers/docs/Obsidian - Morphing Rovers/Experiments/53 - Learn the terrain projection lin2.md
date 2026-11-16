---
type: experiment
tags: [rovers/experiment]
method: Matched fixed versus trainable lin2 projection
kind: Learn the terrain pathway after the frozen CNN
scope: 5321 versus 15561 trainable values
platform: Local CPU
status: complete
outcome: Learning lin2 does not beat the best matched control in this budget. Keep the separately selected fitness and collection choices.
---

# 53 - Learn the terrain projection lin2

[[00 - Start here|Project home]] · [[52 - Expand state and memory training on own journeys]] · [[51 - Learn the state representation and recurrent weights]]

## Why test this layer?

The state/memory experiments found a rover with **2.331062 fitness and 27/30
collections**. Further training mostly stalled. The CNN and the layer mapping
its output into the shared hidden layer had remained fixed.

The CNN produces **256 values**. `lin2` maps them into **40 terrain values**,
which join the 40 values from the state branch before the merged Sigmoid.
Learning lin2 changes how the controller interprets the existing terrain
features. It does not create new convolution filters or change the rover masks.

`lin2` has no bias: its 40-by-256 weight matrix contains **10,240 values**.

| Arm | Trainable scope | Values |
|---|---|---:|
| fixed_lin2 | inp, lin3, lin4, recurr, steering row | 5,321 |
| learn_lin2 | Same layers plus lin2 | 15,561 |

Both models start from the same verified 27-collection rover. Only lin2
trainability differs. The CNN, morph-output row, masks, activations and pooling
codes stay fixed. Exported candidates remain ordinary 19,133-value rovers.

## Data and computation

We reuse **11,192** original observations and **9,667** observations
from the 27-collection rover's own journeys, already labelled in expansion
round 3. Teacher suggestions are unchanged: predictive direct aim within 44
units, four-step terrain advice farther away. No new teacher collection is
needed for this experiment.

Each arm gets the same 50/50 old/own mixture, with equal total weight per
scenario within each set. Training carries each model's own memory along the
recorded sequences and detaches gradients every 16 movements. Sensor inputs
remain recorded; there are no gradients through simulator physics.

To train lin2, we cache its **inputs**, the 256 CNN features, instead of its
40 outputs. Native source replays reproduce every state, memory, feature and
route from both datasets exactly. Both arms use this same new decomposition.
The fixed-lin2 control is trained and evaluated fresh because recomputing the
projection in batches can introduce tiny floating-point differences from the
previous cached-output experiment. That older candidate is not silently reused
as the matched control.

The two arms start with identical predictions. Their initial gradients for
all shared parameters match exactly. The expanded model has a finite, nonzero
lin2 gradient. Batched features differ from native one-at-a-time features by
at most **0.000003448**.

## Training budget

- Fresh Adam per arm, learning rate **0.0001**, gradient norm limit **1**.
- The same raw steering MSE and sequence weighting.
- Saved checkpoints at **25, 100 and 300 additional updates**.
- Each saved checkpoint drives all 30 complete native NN journeys.
- Actual evaluation has no teacher override.

Optimizer state is retained at each checkpoint for any deliberate future
continuation. Parameters must remain within chromosome bounds. Export checks
verify allowed scope, unchanged masks/configuration, and exact roundtrip.
Reloaded models must reproduce their fitted predictions exactly. The expanded
checkpoints must actually change lin2 weights.

## Actual journey results — 16 November 2026

Lower fitness is better. These are means of individual scenario scores.

| Extra updates | Fixed lin2 fitness | Collected | Learn lin2 fitness | Collected |
|---|---:|---:|---:|---:|
| 25 | 2.391395195 | 24/30 | 2.362299860 | 25/30 |
| 100 | 2.352871990 | 25/30 | 2.361107802 | 24/30 |
| 300 | 2.330891538 | 25/30 | 2.331763232 | 26/30 |

Starting 27-collection reference: **2.331061836 / 27**.
Previous strict fitness record: **2.330891530 / 25**.

Best matched control: **2.330891538 / 25**, `fixed_lin2_300`.
Best expanded model: **2.331763232 / 26**, `learn_lin2_300`.

At 300 updates, raw training MSE is **0.290104** for the control and
**0.282981** for the expanded model. Copying loss and actual driving
are separate measurements; the journey table determines selection.

## Decision

**Learning lin2 does not beat the best matched control in this budget. Keep the separately selected fitness and collection choices.**

Selected strict fitness: **2.330891530 / 25**.
Selected collection choice: **2.331061836 / 27**.

Fitness candidate: `baselines/best_state_memory_2_330892.npy`.
Collection candidate: `baselines/best_state_memory_2_331062.npy`.

This tests one layer scope, dataset mixture and optimizer budget on the 30
known optimization scenarios. It does not establish a general limit for lin2,
the CNN, or performance on unseen maps. A gain relative to the matched control
can differ from a gain relative to the saved references.

## Verification and artifacts

All six saved checkpoints receive complete native evaluation. Every route's
score and collection flag reconstruct independently. New selected records are
saved, reloaded, and repeated on all 30 scenarios; their full routes and
per-case scores must match exactly. Existing references remain preserved.

Runtime: **6.87 minutes locally**. New evaluation journeys:
**180**; independent confirmation journeys:
**0**. Kaggle was not needed.

Runner: `searches/predictive/compare_terrain_projection_training.py`.
`--check-only` caches and verifies inputs and gradients without fitting or
evaluating candidates. `--resume FOLDER` checks source/data/code provenance,
replays deterministic training and reuses completed caches and evaluations.

Run: `results/predictive/terrain_projection_20261116_170018_878362Z/`.
`comparison.csv` summarizes the candidates; `scenario_comparison.csv` contains
per-case outcomes. Checkpoint folders retain `candidate.npy`, `fit.json`,
`training_state.pt`, scenario scores and routes.

[[terrain_projection_summary.json|Full comparison]] · [[terrain_projection_setup.json|Matching and gradient checks]] · [[terrain_projection_report.json|Verified interpretation]]

![[terrain_projection_comparison.png]]
