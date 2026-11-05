---
type: experiment
tags: [rovers/experiment]
method: Compare small mask updates and local terrain lookahead
kind: Teacher and mask comparison
scope: All 30 scenarios
platform: Local CPU
status: completed
outcome: route_teacher
---

# 18 - Compare mask updates and route lookahead

[[00 - Start here|Project home]] · [[Experiment register.base|Experiment table]]

## Question
Which first experiment is worth continuing: small terrain-informed changes to
mask 2, or terrain-aware route choices with all masks fixed?

## Shared reference
Use the saved 3.380890 network and the original predictive teacher. Both teacher
branches are compared with the same reference on the same 30 scenarios. The
actual network is also tested before and after the proposed mask change.

## Mask experiment
Propose 16 updates, each moving mask 2 by 5% toward an individual difficult
recorded patch. Use at most one patch per journey, visiting maps round-robin.
Keep proposals only when the group of four masks improves its average
best-available speed factor on all 9,561 recorded patches.

The screen accepted 14 updates and improved
coverage from 0.484134 to
0.537823. Other masks and network weights stay fixed.

## Route experiment
Keep all masks fixed. Compare the original teacher turn with turns -1, -0.5,
0, 0.5, and 1, predicting four steps for each. Continue each forecast with the
original steering rule; execute only the first chosen turn and then replan.
Terrain sampling uses only the current 89 x 89 observation. Speed, old-heading
movement, mode choice, and cooldown follow the simulator's ordering. Future
morph requests are approximated by holding the current request constant.

The heuristic combines elapsed steps, remaining distance divided by maximum
speed, and remaining heading error divided by the maximum turn. This is a local
planner, not a global shortest-time solver. No experiment yet isolates how much
of its gain comes from terrain prediction versus the horizon or heading heuristic.

## Results
Lower fitness is better. Teacher results are diagnostics, not exported network scores.

| Policy | Fitness | Samples collected | Evaluation seconds |
|---|---:|---:|---:|
| Original teacher | 2.361953 | 27/30 | 43.7 |
| Small-update masks + original teacher | 2.403937 | 26/30 | 37.2 |
| Original masks + route lookahead | **1.738586** | **28/30** | 154.2 |
| Original actual network | 3.380891 | 18/30 | 25.6 |
| Proposed masks + same actual network | 3.467110 | 14/30 | 26.1 |

## Decision
The route teacher improves reference fitness by **26.39%** in this test.
The promising teacher direction is **route_teacher**.
Retained exported network: **original network**.
The route teacher still needs a separate learning experiment before its behavior
can be represented by a trained challenge candidate.

This is one setting per method on the same challenge scenarios, not unseen
validation maps. It identifies a useful next direction rather than establishing
the best possible mask or planning algorithm.

## Files
- Runner: `searches/diagnostics/compare_masks_and_routes.py`
- Mask proposals: `searches/masks/search_mask2_patch_updates.py`
- Local planner: `searches/predictive/terrain_lookahead_teacher.py`
- Instructions: `docs/guides/masks_vs_routes.md`
- Run: `results/teacher/mask_vs_route_20261105_165447_426429Z/`
- `best_network_candidate.npy`: retained actual network.
- `mask_search/trials.csv`: score and acceptance for every proposed mask update.
- Five branch CSVs and route JSONs; six per-map comparison pictures.
- [[mask_route_summary.json|Full summary]] · [[mask_route_verification.json|Verification]]

![[mask_route_map4.png]]

[[16 - Terrain coverage of existing masks]] · [[17 - Average difficult terrain for mask 2]]
[[Predictive steering]] · [[Fitness and fair comparisons]]
