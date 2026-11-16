---
type: experiment
tags: [rovers/experiment]
method: Continue model and Adam state, matched frozen-CNN control
platform: Local CPU
status: complete
outcome: learn_conv2_300 improves the verified fitness record to 2.307824 / 27. Collection choice: 2.307824 / 27.
---

# 55 - Continue conv2 training with saved Adam state

[[00 - Start here|Project home]] · [[54 - Learn convolution filters and test morph requests]] · [[52 - Expand state and memory training on own journeys]]

## Question

The first conv2 pilot produced **2.314890 fitness / 26 collections** after
100 updates. Should we continue training rather than change another parameter?
We extend that same training trajectory and the matched frozen-CNN control.

## What continuing actually means

Each arm loads its own `training_state.pt` from update 100. It restores both
network tensors and Adam's state: the running gradient averages, squared-gradient
averages and update counters. Loading only the chromosome and making a new Adam
optimizer would reset those averages. That would be a different experiment.

All restored counters must equal 100; moments must be finite and have the
correct shapes. Exporting the restored model must reproduce its saved candidate
exactly. New checkpoints repeat these checks with counters 200 or 300.

The seeded sampler reconstructs the complete 300-batch schedule. Its first
100 batches must exactly match the previous run's saved schedule. Training uses
only **batches 101–300**. Both arms receive the same new batches.

| Arm | Trainable scope | Values |
|---|---|---:|
| Frozen CNN control | inp, lin3, lin4, recurr, steering output row | 5,321 |
| Learn conv2 | Same scope plus second-convolution weights and biases | 7,385 |

The first convolution, lin2, morph-output row, masks, activations and pooling
remain fixed. We do not repeat the first-convolution or morph-gate experiments.
Earlier protected rovers and the working baseline remain unchanged.

## Training and evaluation

- Same **11,192 original** and **9,667 own-journey** examples and hybrid labels.
- Reuse the previously verified terrain-image caches; no new teacher collection
  or source-route replay is required.
- Adam learning rate **0.0001**, gradient norm limit **1**, raw steering MSE.
- Each batch has 8 sequences of 16 steps: 4 old and 4 own-journey windows.
  Scenarios are sampled uniformly within each dataset.
- A window begins with recorded source memory; the current model generates
  memory inside that window. Sensors remain recorded during fitting.
- Save at **200 and 300 total updates**: 100 and 200 additional updates.
- All four new saved candidates drive all **30 complete native scenarios**.
  Evaluation has no teacher overrides or gradients through simulator physics.

The 100-update journey results are reused after verifying saved identities,
scores and routes. They are not simulated again. New selected records receive
an independent save/load repeat on all 30 cases; routes and scores must match
exactly. Export checks enforce chromosome bounds and allowed parameter scope.

## Actual results — 16 November 2026

| Total updates | Frozen CNN fitness ↓ | Collected | Learn conv2 fitness ↓ | Collected |
|---|---:|---:|---:|---:|
| 100 | 2.383388567 | 25/30 | 2.314889959 | 26/30 |
| 200 | 2.545478102 | 22/30 | 2.546200776 | 22/30 |
| 300 | 2.381049589 | 26/30 | 2.307823662 | 27/30 |

The separately protected 27-collection rover has fitness **2.331061836**.

## Decision

**learn_conv2_300 improves the verified fitness record to 2.307824 / 27. Collection choice: 2.307824 / 27.**

Selected fitness: **2.307823662 / 27**.
Selected collection choice: **2.307823662 / 27**.

More optimizer updates are not guaranteed to improve a closed-loop journey.
We select from completed native evaluations and preserve the earlier checkpoints.
This comparison covers the 30 known optimization scenarios; it does not prove
generalization to unseen terrain or starting positions.

Runtime: **3.24 minutes locally**.
New native evaluation journeys: **120**.
Independent new-record confirmation journeys: **30**.
Kaggle was not needed for this focused continuation.

Runner: `searches/predictive/continue_conv2_training.py`.
Run: `results/predictive/conv2_continuation_20261116_180713_830703Z/`.
Each checkpoint retains `candidate.npy`, `training_state.pt`, `fit.json`,
scenario scores and recorded routes. `--resume FOLDER` verifies provenance,
replays continuation from the fixed 100-update checkpoints and reuses completed
native evaluations. It does not rerun already completed scenario journeys.

[[conv2_continuation_summary.json|Complete comparison]] · [[conv2_continuation_report.json|Independent verification]]

![[conv2_continuation.png]]
