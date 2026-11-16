---
type: experiment
tags: [rovers/experiment]
method: Matched state-and-memory sequence training
kind: Broader neural-network training
scope: 1681 versus 5321 trainable parameters; 100 Adam updates each
platform: Local CPU
status: complete
outcome: New verified best fitness 3.038392 with 20 collections
---

# 51 - Learn the state representation and recurrent weights

[[00 - Start here|Project home]] · [[50 - Optimize steering by actual mission fitness]] · [[49 - Compare recorded memories and sequence training]] · [[Imitation learning and loss]]

## Question

Earlier gradient experiments trained steering alone, or lin4 plus steering.
Even sequence training left the recurrent weight matrix and state-processing
layers fixed. Can learning those layers improve actual driving?

This tests that possibility. It does not assume frozen layers explain every
failure or that a lower imitation loss must improve mission fitness.

## What changes

Both candidates start from the immutable 0.95 working rover. The comparison is:

| Candidate | Trainable layers | Trainable values |
|---|---|---:|
| Matched control | lin4 and steering output row | 1,681 |
| State + memory | inp, lin3, lin4, recurr and steering output row | 5,321 |

`inp` processes the nine rover-state values. `lin3` projects those features
before they join the terrain contribution. `lin4` and `recurr` together form
the next memory. The steering row converts that memory into a turn command.

Previously we could adjust the final interpretation of existing features.
Here we also let the network change the state features and how old memory
affects the next memory.

The masks, CNN, terrain projection lin2, morph-output row, activations and
pooling codes stay fixed. The complete saved rover remains an ordinary
19,133-value challenge candidate; no runtime teacher or custom controller
is required. A fixed morph row can generally change its output when features
change. For this source, its unchanged bias minus the sum of absolute mode
weights is +5.783442, so its raw morph request stays positive for every possible
final Tanh feature vector. This verifies the request sign, not identical mode
sequences along changed terrain routes.

## Same data and training budget

Both arms use experiment 46's **11,192 observations** from the working rover's
30 journeys. Within 44 units of the sample, labels use predictive direct aim;
farther away they use the four-step terrain teacher. We did not change these
labels for the broader model.

- 100 Adam updates, learning rate 0.0001, gradient norm limit 1.
- Raw steering MSE, with equal total loss weight per scenario.
- Each model generates its own memory along each recorded sequence.
- Memory values carry across steps; gradients are detached every 16 steps.
- Terrain and rover-state inputs remain recorded during fitting. Gradients
  do not run through terrain selection, rover movement or simulator physics.

Terrain contributions are cached after lin2, before merging with the state
branch. This makes broader training inexpensive. The fresh matched control
uses the same decomposition; it is not the historical experiment-49 candidate.

## Checks before the full comparison

The unchanged source reproduces all 30 recorded routes, states, memories and
features exactly. Cached/batched decomposition differs from native features
by at most 0.000001073.

An independent 32-step learning probe reduces raw MSE from **0.524938** to
**0.130138** in 40 updates at probe-only learning rate 0.001, roughly 75%.
Every intended trainable tensor has finite nonzero gradients and changes.
The probe model is discarded; both main fits start fresh from the same source.

In the main fit, the state branch and recurrent matrix also receive nonzero
gradients and change. Export checks verify bounds, unchanged parameter scope,
unchanged masks/configuration and chromosome roundtrip. A reloaded model
reproduces its training-stream predictions exactly.

## Actual journey results — 16 November 2026

Lower fitness is better. These are means of the individual scenario scores.

| Saved NN | Mean fitness | Samples collected |
|---|---:|---:|
| Working 0.95 | 3.099548920 | 20/30 |
| Previous fitness record | 3.087069770 | 17/30 |
| Previous collection record | 3.159890346 | 21/30 |
| Matched lin4 control | 3.607776399 | 15/30 |
| **State + memory** | **3.038391622** | **20/30** |

This is **1.58% lower fitness than the previous fitness record**,
with three more collections. The separate 21-collection candidate remains the
collection record. The Map 6 Scenario 3 near miss is still not collected.

The comparison takes **2.28 minutes locally**, including source replays and
60 fresh trial journeys. Kaggle is not needed for this budget.

## Independent saved-winner confirmation

After selecting the new winner, we reload its file and call the public
`udp.fitness(candidate, record)` for **30 additional journeys**. All paths,
directions, modes, efficiencies and per-case scores match the first evaluation
exactly. Route reconstruction verifies all collection flags.

The public fitness result is **3.038391352**. Its tiny difference from the mean
above (0.000000270) comes from floating-point accumulation in the public
function. It is not a changed route or a failed repeat. Confirmation takes
another **23.8 seconds**. No teacher overrides are used in either evaluation.

## Decision and files

Keep this candidate as the new verified fitness record. Preserve the immutable
working reference and the 21-collection alternative. Broader state/memory
training is worth continuing; do not automatically launch another sweep.

Protected copy: `baselines/best_state_memory_3_038392.npy`, with adjacent JSON
provenance and checksums. The old working baseline is not replaced.

Run folder: `results/predictive/state_memory_steering_20261116_152242_505226Z/`.
The winning export is `state_memory/candidate.npy`, also `best_candidate.npy`.
`summary.json` compares the candidates; `winner_confirmation.json` records the
independent repeat; `scenario_comparison.csv` contains per-case differences.

Runner: `searches/predictive/compare_state_memory_steering.py`.
`--check-only` prepares inputs and runs the small learning probe only.
`--resume FOLDER` checks provenance, replays deterministic training and reuses
completed input/evaluation checkpoints in the same environment.

[[state_memory_summary.json|Full comparison]] · [[state_memory_winner_confirmation.json|Independent confirmation]] · [[state_memory_small_sequence_probe.json|Gradient and small-sequence check]]

![[state_memory_comparison.png]]

## What this establishes

The broader scope wins this controlled, fixed-budget comparison on the 30 known
optimization scenarios. That supports further work on this direction.
It does not prove which of inp, lin3 or recurr contributes most, that this is
the best training budget, or that the gain transfers to unseen maps. Several
layers change together. Sensor inputs remain recorded during training, so
learning from the rover's new journeys is a separate future experiment.
