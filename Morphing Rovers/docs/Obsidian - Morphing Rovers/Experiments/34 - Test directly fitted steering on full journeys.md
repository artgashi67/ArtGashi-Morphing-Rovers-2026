---
type: experiment
tags: [rovers/experiment]
method: Export direct least-squares steering fit and evaluate full NN journeys
kind: Output-only control
scope: All 30 known challenge scenarios
platform: Local CPU
status: complete
outcome: Lower copying MSE but fitness worsens to 4.045020 and collections fall to 10; retain prior checkpoints
---

# 34 - Test directly fitted steering on full journeys

[[00 - Start here|Project home]] · [[33 - Diagnose output fitting and frozen layers]]

## Result

| Candidate | Recorded raw MSE ↓ | Full NN fitness ↓ | Samples |
|---|---|---|---|
| Starting NN | 0.510965 | 3.087070 | 17/30 |
| Adam: 100 updates | 0.505604 | 3.139301 | 19/30 |
| Direct least squares | 0.447629 | 4.045020 | 10/30 |

**Reject the directly fitted candidate as an improvement.** Keep the existing
3.087070 / 17 fitness winner and 3.139301 / 19 collection alternative.

## What we did

1. Load the 41 coefficients from the offline least-squares diagnostic.
2. Insert 40 steering weights and one bias into a copy of its source rover.
3. Keep masks, activations, earlier weights and recurrent weights fixed.
4. Save and reload the complete chromosome. Verify bounds, round-trip and scope.
5. Evaluate that saved NN on all 30 complete journeys without teacher overrides.
6. Reuse existing reference scores from the same source and library versions.

The double-precision fit becomes float32 controller parameters when exported.
Its actual raw MSE is 0.447629452, agreeing with the
diagnostic within rounding tolerance. The normal-equation residual is checked
before evaluation. This verifies that the lower copying loss was transferred
into the actual saved network rather than remaining in a separate training copy.

## What it means

Simply reaching the minimum of this fixed-feature raw-MSE objective did not
improve driving. The raw-MSE fit is optimal for recorded source observations,
not for the simulator's journey fitness. Different steering changes the later
positions and recurrent states the network encounters.

This result does not prove that every intermediate output fit, regularized fit,
or output-only method fails. It also does not prove that training a hidden layer
will succeed. It establishes that this particular direct fit is a worse driver.

Only this cheap control was executed. A possible next experiment is training
`lin4` and the steering row with masks and activations fixed; it has not been
started. All training and evaluation cases here are known challenge cases,
not an unseen-map validation set.

## Files and verification

- Runner: `searches/predictive/test_least_squares_control.py`.
- Run: `results/predictive/least_squares_control_20261110_172856_336772Z/`.
- `candidate.npy`: directly fitted trial, retained as evidence, not a promoted winner.
- `fit.json`: actual exported copying metrics and numerical fit checks.
- `network.csv`, `network_routes.json`: all 30 fresh NN evaluations.
- `progress.json`: per-scenario continuation state for `--resume FOLDER`.
- `best_candidate.npy`: unchanged source checkpoint.
- `best_collection_candidate.npy`: unchanged Adam-100 checkpoint.
- All 30 scores and collection flags reconstruct from saved routes.
- Only the 41 intended parameters differ; chromosome round-trip is exact.
- [[least_squares_control_summary.json|Summary]] · [[least_squares_control_verification.json|Verification]].

![[least_squares_control.png]]
