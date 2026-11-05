---
type: experiment
tags: [rovers/experiment]
method: Blend mask 2 toward average difficult terrain
kind: Mask experiment
scope: All 30 scenarios
platform: Local CPU
status: completed
outcome: Reject screened winner; retain original network
baseline_fitness: 3.380890703201294
best_fitness: 3.380890703201294
---

# 17 - Average difficult terrain for mask 2

[[00 - Start here|Project home]] · [[Experiment register.base|Experiment table]]

## Idea
Instead of matching one difficult patch, average all recorded patches where
even the best existing mask gives speed below 0.5. Blend mask 2 toward this
average. [[16 - Terrain coverage of existing masks]] identified mask 2 as the
smallest contributor on the recorded routes.

## Implementation
Use all **5,750 difficult patches**, selected from the **9,561 recorded patches**.
Average corresponding cells with `patches[difficult].mean(axis=0)`, producing
one 11 x 11 target shape. The average supplies a proposed mask, while all original
patches remain the checker.

For amounts 0, 0.1, 0.25, 0.5, and 1, start from a fresh candidate copy:

```text
new_mask = (1 - amount) * original_mask + amount * averaged_terrain
```

The three other masks and all network parameters remain fixed. Check bounds
and exact chromosome round-trip. The current 3.380890 Kaggle winner supplies
the network; its masks match those in the older teacher recording exactly.

## Patch screen

| Amount | Mean best speed, all patches | Mean best speed, difficult patches |
|---|---:|---:|
| 0 | 0.484134 | 0.264871 |
| 0.1 | 0.484029 | 0.264776 |
| 0.25 | 0.484184 | 0.265058 |
| 0.5 | 0.484329 | 0.265928 |
| 1 | **0.487956** | **0.273698** |

Amount 1 wins this screen. It replaces mask 2 with the average completely.
The easier-patch group mean falls from 0.814957 to 0.811226.

## Fresh journeys
Only the patch-screen winner receives full journey evaluation, against the
unchanged source evaluated in the same local environment. Lower fitness is better.

| Policy | Original fitness | Modified fitness | Original collections | Modified collections |
|---|---:|---:|---:|---:|
| Direct teacher | 2.361953 | 2.448617 | 27 | 26 |
| Saved network | 3.380891 | 3.387479 | 18 | 15 |

## Decision and interpretation
**Keep the original network.** The proposed replacement improves the local
matching proxy but worsens both full-journey policies. This experiment does not
show that every smaller blend would fail: those received only patch screening.

Every difficult patch receives equal weight, so long journeys contribute more
examples and neighboring patches repeat terrain. Different slopes can cancel
in a single average. These are possible limitations, not established causes of
the observed worsening. Changes to speed and mode selection also change later
positions, terrain observations, and network state.

The tests use the same 30 challenge scenarios, not unseen maps.

## Files
- Script: `searches/masks/test_mask2_average_terrain.py`
- Guide: `docs/guides/mask2_average_terrain.md`
- Run: `results/masks/mask2_average_20261105_162813_934248Z/`
- `average_difficult_terrain.npy`: the 11 x 11 average.
- `patch_screen.csv`: all blend screening results.
- `summary.json`: settings, paired journey results, and decision.
- `proposed_candidate.npy`: rejected full replacement.
- `best_network_candidate.npy`: identical to `starting_candidate.npy`.
- [[mask2_average_summary.json|Saved summary]]

![[mask2_average_comparison.png]]

[[06 - Scaling one rover mask]] · [[Fitness and fair comparisons]]
