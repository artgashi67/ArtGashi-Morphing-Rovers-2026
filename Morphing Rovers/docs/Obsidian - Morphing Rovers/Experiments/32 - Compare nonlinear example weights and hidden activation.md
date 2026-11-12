---
type: experiment
tags: [rovers/experiment]
method: Fixed nonlinear example importance versus final hidden activation change
kind: Controlled imitation-learning comparison
scope: All 30 known challenge scenarios
platform: Local CPU
status: complete
outcome: "Fitness choice: Starting NN at 3.087070 / 17 samples. Collection choice: Ordinary training at 3.139301 / 19 samples."
---

# 32 - Compare nonlinear example weights and hidden activation

[[00 - Start here|Project home]] · [[31 - Learn four-step teacher steering on NN journeys]]

## Question

Can we improve the NN by changing how much examples matter, or by changing a
nonlinear transformation inside the existing network? Test the ideas separately.

## Result

| Method | Full NN fitness ↓ | Samples | Evaluation |
|---|---|---|---|
| Starting NN | 3.087070 | 17/30 | Reused after exact replay check |
| Ordinary training | 3.139301 | 19/30 | Reused after exact replay check |
| Weighted examples | 3.368918 | 17/30 | New full evaluation |
| Softsign activation | 8.672416 | 0/30 | New full evaluation |

Fitness choice: Starting NN at 3.087070 / 17 samples. Collection choice: Ordinary training at 3.139301 / 19 samples.

These are actual NN journeys. The teacher supplies training targets but does not
override steering in these evaluations. This tests one setting per idea; it does
not establish that all weighting functions or activation changes help or fail.

## What changed

Both experiments start from the same 3.087070 / 17-collection candidate. They
use the same 11,229 observations, Adam learning rate 0.0001 and 100 updates.
Only 40 steering weights and one bias are trained. Masks stay fixed.

**Weighted examples:** calculate `d = abs(source_command - teacher_target) / 2`,
then `importance = 0.1 + 0.9*d**2`. Larger disagreements get more influence.
Importance stays fixed while training. Normalize within each scenario so all
30 scenarios still contribute equally. This importance is separate from the
neural weights being learned; disagreement is not a measured terrain difficulty.

**Activation alternative:** the saved candidate already uses Tanh at its final
hidden layer. Change that existing activation gene to Softsign, then train its
steering row with ordinary scenario-balanced loss. Recalculate features from the
same saved terrain, state and source input memories. On new journeys the changed
network generates its own recurrent memory; morph requests can change too.
This changes a hidden activation, not raw terrain or rover-state inputs.

**Ordinary control:** replay its cheap training and require exact agreement with
the earlier 100-update candidate, then reuse its verified 30 journey scores.
No previously completed journey sweep is repeated for the control.

## How to interpret it

Training error measures agreement on saved observations. Complete journeys
measure the consequences of changed actions and memory. Changing the activation
can alter behaviour substantially even while earlier weights remain fixed.
The weighted objective is different from ordinary MSE; compare methods using
the ordinary MSE and, ultimately, their full journeys.

All examples and checkpoint choices use the known challenge scenarios. This is
not an independent unseen-map validation set. No combined weighting-plus-activation
experiment was run.

## Files and checks

- Runner: `searches/predictive/compare_nonlinear_influence.py`.
- Guide: `docs/guides/nonlinear_influence_comparison.md`.
- Run: `results/predictive/nonlinear_influence_20261110_171211_567520Z/`.
- `example_weights.npz`: frozen difficulties, importance and loss weights.
- Per-method folders: exported candidates, fit statistics and learning curves.
- New methods: all 30 actual NN scores, routes and per-scenario resume files.
- `best_candidate.npy`: lowest mean fitness, including the unchanged NN.
- `best_collection_candidate.npy`: most collections, lower fitness breaks ties.
- All 60 new case scores reconstruct from the saved trajectories.
- All new chromosomes round-trip and satisfy bounds; only the intended genes change.
- Original input reconstruction reproduces saved features exactly at 90 checks.
- New activation preserves teacher-conditioning morph-request signs on all recorded states.
- [[nonlinear_comparison_summary.json|Summary]] · [[nonlinear_comparison_verification.json|Verification]].

![[nonlinear_comparison.png]]
