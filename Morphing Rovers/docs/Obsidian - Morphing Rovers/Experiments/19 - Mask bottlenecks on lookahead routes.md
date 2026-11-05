---
type: experiment
tags: [rovers/experiment]
method: Record unchanged masks on frozen lookahead journeys
kind: Diagnostic
scope: All 30 scenarios
platform: Local CPU
status: completed
outcome: Mask 2 remains least contributing; slow aligned sections identified
---

# 19 - Mask bottlenecks on lookahead routes

[[00 - Start here|Project home]] · [[Experiment register.base|Experiment table]]

## Question
After improving route choice, where do the existing masks still handle terrain
poorly? Recalculate usage and unique contribution on the new routes instead of
reusing old-route statistics.

## Method and verification
Freeze the four-step local lookahead teacher from [[18 - Compare mask updates and route lookahead]].
Use the saved 3.380890 network's original masks and mode requests. Record all
four matching factors, terrain, active mode, cooldown, heading error, target
distance, and steering command at every movement step.

The 30 scores, collection outcomes, and complete recorded trajectories match
the previous lookahead run **exactly**. The source chromosome is unchanged.
No masks were tuned and no network was trained.

## Results
- Local runtime: **2.53 minutes**; no Kaggle upload was needed.
- Teacher fitness: **1.738586**, collecting **28/30**.
- Recorded patches: **7,409**.
- Best available speed below 0.5: **2,379 patches (32.1%)**.
- Poor matching while within 15 degrees of the target bearing: **1,307 steps**.
- Cooldown active with an available speed-factor gap above 0.05: **1,090 steps**.
- Target-heading error above 45 degrees: **633 steps**.

These categories overlap. Heading away from the target can be part of a useful
detour. Counts describe observations, not proven causes or recoverable time.

On the old direct-teacher routes, 60.1% of 9,561 patches were poorly matched.
The new 32.1% describes a different collection of visited patches; this is not
a same-patch comparison or proof that any single planning component caused it.

## Which form contributes least now?
Removal loss means the drop in best-available speed after removing one mask,
averaged across every recorded patch.

| Mask | Movement steps used | Average removal loss |
|---|---:|---:|
| 0 | 2,417 | 0.029246 |
| 1 | 2,162 | 0.007979 |
| 2 | 1,583 | **0.002259** |
| 3 | 1,247 | 0.002862 |

Mask 3 is used least, but **mask 2 still contributes least on average**. Usage
and unique contribution answer different questions. None of the masks is unused.

## Sections worth inspecting first
Ranked here by the number of poorly matched steps while aligned within 15 degrees:

| Map | Scenario | Total steps | Poorly matched and aligned | Collected |
|---|---:|---:|---:|---|
| 5 | 1 | 366 | 140 | Yes |
| 3 | 3 | 500 | 102 | No |
| 5 | 4 | 320 | 95 | Yes |
| 2 | 4 | 355 | 82 | Yes |
| 3 | 2 | 188 | 80 | Yes |
| 5 | 5 | 361 | 77 | Yes |

These sections are candidates for a focused mask experiment with the route
teacher held fixed. They do not establish that replacing mask 2 improves the
whole mission; any proposed mask still needs paired full-journey evaluation.

## Files
- Recorder: `searches/masks/inspect_teacher_masks.py --teacher lookahead`
- Guide: `docs/guides/teacher_mask_diagnostic.md`
- Run: `results/masks/lookahead_masks_20261105_170833_781606Z/`
- `terrain_patches.npz`: arrays `(7409, 11, 11)` and `(7409, 4)`.
- `steps.csv`: patch indices, coordinates, heading, cooldown, and all factors.
- `scenario_scores.csv`: scores and diagnostic counts for each journey.
- `mask_contribution.csv`, `mask_usage.csv`, and `routes.json`.
- [[lookahead_mask_summary.json|Summary]] · [[lookahead_mask_verification.json|Verification]]

![[lookahead_weakest_patches.png]]

[[16 - Terrain coverage of existing masks]] · [[Fitness and fair comparisons]]
