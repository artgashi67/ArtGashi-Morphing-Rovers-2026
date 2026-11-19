---
type: experiment
tags: [rovers/experiment]
method: Eight terrain-derived shape coordinates and mission-score-guided pilot
platform: Local CPU
status: complete
outcome: baseline; selected fitness 2.300927, 28 samples
---

# 58 - Search mask shapes using actual mission fitness

[[00 - Start here|Project home]] · [[57 - Refine masks on the 28-sample network]]

## What changed

Experiment 57 selected mask edits by fixed-patch matching, then checked missions.
Here, recorded terrain constructs **eight shape directions**, while full native
mission scores select candidates and determine the next two tests. Neural
weights, biases, activations and the four mask centre values remain fixed.

## Eight controls instead of 484 independent cells

Each mask has two controls. A moves toward the average difficult terrain it
matches best. B changes a second major terrain pattern that A does not describe.
The code obtains B from the weighted covariance of the recorded patches.

```text
candidate masks = original masks + x0*d0 + x1*d1 + ... + x7*d7
```

The 9,506 verified native movement patches come from the current 28-sample NN.
Use patches where every original mask is below half speed, assigning each to
its best matching form. Hard-patch group sizes: **1,343 / 516 / 1,446 / 1,174**.
Each represented case has equal total weight within its mask group. Terrain
vectors are normalized to the source mask's norm for basis construction;
the simulator continues to receive its original, unmodified terrain views.

Direction norm is 20% of source mask norm. Positive/negative coefficients add
or subtract a coordinated pattern; they do not scale the whole mask. Zero
coefficients reproduce the original chromosome exactly. The full coefficient
box [-1,1]^8 is in bounds. These are selected experimental scales, not guarantees
that the useful masks lie within this representation or range.

![[mask_shape_directions.png]]

## Pilot and actual results

Four individual A-direction tests use coefficient 0.5. Four mixtures use two
vectors and their opposites, with coefficient magnitudes 0.35. These eight
saved rovers each drive all 30 native cases without teacher steering.

The score-guided anchor is **mean_mask_0**.
The code chooses the lowest full score among initial candidates retaining all
baseline collections. If none does, it uses the lowest score as a search direction,
without promoting that candidate. It tests half and 1.5 times those coordinates.

| Candidate | Mean fitness ↓ | Collected |
|---|---:|---:|
| Current rover | 2.300927075 | 28/30 |
| mean_mask_0 | 2.326838307 | 27/30 |
| mean_mask_1 | 2.350297081 | 26/30 |
| mean_mask_2 | 2.335247485 | 25/30 |
| mean_mask_3 | 2.340410431 | 27/30 |
| mixed_a | 2.370492029 | 27/30 |
| mixed_a_opposite | 2.368893135 | 25/30 |
| mixed_b | 2.377510325 | 24/30 |
| mixed_b_opposite | 2.342946712 | 26/30 |
| adaptive_half | 2.317213750 | 27/30 |
| adaptive_farther | 2.329938595 | 28/30 |

**Decision:** Keep the original **2.300927 / 28** rover. None of the ten tested candidates improves mean fitness. This pilot does not justify a larger Kaggle run of the same search setup.

This is a small deterministic pilot, not differential evolution and not a search
of all possible mask shapes. All 30 cases are known optimization cases, not
unseen validation. A worse proposal can guide another comparison while the
protected reference remains unchanged.

![[mask_shape_missions.png]]

## Verification and files

**300 fresh candidate/confirmation journeys**. The previously
verified same-environment baseline is reused. Every proposal's bounds, centre
values, fixed NN suffix, exact chromosome roundtrip, full mean score, route-derived
fitness and collection flags pass the review. Only complete 30-case evaluations
are compared. Source runtime: Torch **2.14.1+cpu**, NumPy **2.5.4**.

A relative output-path error interrupted reporting after the first candidate.
The path handling was corrected and the saved 30 cases were reused, not repeated.
Old/new runner snapshots and the correction are retained in the result folder.
The final invocation took 4.65 minutes; this excludes
the first candidate's earlier invocation.

Runner: `searches/masks/search_mask_shape_missions.py`.
Guide: `docs/guides/mask_shape_missions.md`.
Results: `results/masks/mask_shape_missions_20261118_162139_132988Z`.

Read `candidate_at` → `initial_designs` → `evaluate` → `build_basis` to follow
the eight controls, candidate comparisons, score feedback and terrain basis.

[[mask_shape_missions_results.json|Verified scores, coordinates and scope checks]]
