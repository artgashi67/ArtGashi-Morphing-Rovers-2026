---
type: experiment
tags: [rovers/experiment]
method: Matched difficult-only versus all-recorded-terrain shape basis
platform: Local CPU
status: complete
outcome: baseline; retained 2.300927 / 28
---

# 59 - Compare all terrain with difficult-only mask directions

[[00 - Start here|Project home]] · [[58 - Search mask shapes using actual mission fitness]]

## Question and distinction

Could constructing shapes only from difficult patches neglect useful matches on
ordinary terrain? The old pilot used **4,479 difficult patches** to propose shape
changes, although it already scored every candidate on all 30 complete journeys.

The new pilot constructs the directions from **all 9,506 recorded patches**.
That includes easy, moderate and difficult matches from the current rover's
routes. It covers recorded routes, not all positions on the maps or unseen maps.

The masks describe terrain matching and speed. The simulator chooses the best
matching form when switching is permitted. The fixed NN still controls steering;
building a broader basis does not itself train route choice.

## Matched comparison

The source NN and four starting forms, eight-variable representation, direction
norms, eight initial coefficient vectors, two-probe adaptive rule, native physics,
runtime and full-mission scoring are unchanged. Only terrain selection changes.
The old hard-basis arrays reproduce exactly with the updated code. All eight
new initial candidates have new fingerprints; the old journeys are reused.

| Best-matching mask group | Difficult-only patches | All patches |
|---|---:|---:|
| 0 | 1,343 | 2,499 |
| 1 | 516 | 2,058 |
| 2 | 1,446 | 2,198 |
| 3 | 1,174 | 2,751 |

Within each mask group, every represented scenario has equal total weight.
Both versions still normalize terrain vectors to the source mask's norm before
constructing the mean/variation directions. The full coefficient box remains
in bounds, and zero coefficients reconstruct the source rover exactly.

![[all_terrain_mask_directions.png]]

## Results and decision

Baseline: **2.300927075 / 28 collections**.

| Candidate | Difficult-only fitness / collections | All-terrain fitness / collections |
|---|---:|---:|
| mean_mask_0 | 2.326838 / 27 | 2.323124 / 27 |
| mean_mask_1 | 2.350297 / 26 | 2.349806 / 27 |
| mean_mask_2 | 2.335247 / 25 | 2.337677 / 27 |
| mean_mask_3 | 2.340410 / 27 | 2.331441 / 28 |
| mixed_a | 2.370492 / 27 | 2.352902 / 25 |
| mixed_a_opposite | 2.368893 / 25 | 2.362827 / 25 |
| mixed_b | 2.377510 / 24 | 2.353587 / 26 |
| mixed_b_opposite | 2.342947 / 26 | 2.346171 / 27 |
| adaptive_half | 2.317214 / 27 | 2.335071 / 28 |
| adaptive_farther | 2.329939 / 28 | 2.324853 / 26 |

The first eight rows compare identical coefficients in different bases. The
last two use each arm's score-selected anchor; coefficients can differ there.
The all-terrain version improves 6/8
matched initial scores relative to their hard-only counterparts. That comparison
does not replace the comparison with the original protected rover.

Best new all-terrain score: **2.323123908 / 27**
from `mean_mask_0`. **Decision:** Keep the current **2.300927 / 28** rover. The broader basis does not produce a selected improvement in this pilot.

The two direction sets remain fairly similar (cosine similarities 0.941–0.998).
This is a comparison within the same eight-direction representation and step
range. It does not establish that broader terrain coverage is unhelpful in general,
nor does it prove the existing masks optimal.

![[all_vs_difficult_masks.png]]

## Code and verification

Runner: `searches/masks/search_mask_shape_missions.py --terrain-set all`.
The default `--terrain-set hard` retains the original mathematical method.
Use the same terrain flag with `--resume FOLDER`. Guide:
`docs/guides/mask_shape_missions.md`.

**300 fresh native journeys**, with old baseline and hard-arm
journeys reused. All new candidates pass scope, bounds, centre preservation,
exact chromosome decoding, full score and route/collection reconstruction checks.
Source baseline file is unchanged. Torch **2.14.1+cpu**,
NumPy **2.5.4**. The final invocation takes
**4.82 minutes**, including basis preparation.

Results: `results/masks/mask_shape_missions_all_20261118_163318_181994Z`.

[[all_terrain_mask_results.json|Paired results, coordinates and verification]]
