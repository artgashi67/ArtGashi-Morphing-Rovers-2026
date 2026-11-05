---
type: experiment
tags: [rovers/experiment]
method: Record four-mask matching on teacher journeys
kind: Diagnostic
scope: All 30 scenarios
platform: Local CPU
status: completed
outcome: All masks contribute; poorly matched terrain recorded
---

# 16 - Terrain coverage of existing masks

[[00 - Start here|Project home]] · [[Experiment register.base|Experiment table]]

## Question
Is there a form we never need, and which terrain patches do all four forms handle poorly?

## Method
Run the direct predictive teacher using the original 6.649377 baseline design,
matching [[09 - Predictive teacher validation]]. At every movement step, record
the same rotated 11 x 11 terrain patch and evaluate all four masks against it.
Keep the original mode requests and cooldown. No weights or masks are changed.

## Results
The diagnostic recorded **9,561 patches** across all 30 scenarios. It reproduced
teacher fitness **2.361953** and **27/30 collections**.

| Mask | Movement steps using this mask | Steps where this mask was best |
|---|---:|---:|
| 0 | 3,099 | 3,512 |
| 1 | 1,984 | 1,436 |
| 2 | 1,669 | 1,628 |
| 3 | 2,809 | 2,985 |

All four masks are used and all four are best on some patches. None is an
obvious unused replacement candidate on these routes.

On **5,750 patches (60.1%)**, even the best mask gives a speed factor below
**0.5**. The lowest best-available factor is **0.11751**. The cutoff of 0.5 is
a descriptive choice, not a rule declaring the masks defective.

Across recorded steps, mean active speed factor is **0.44645** and mean
best-available factor is **0.48413**. The gap does not account for cooldown or
the effect that changing speed would have on future positions and steering.

## Interpretation
A low active factor with a high best factor means an existing form could help.
A low best factor means all four existing forms match that patch poorly.

These recordings support investigating an additional type of terrain match,
but do not yet tell us which mask to replace or how much complete-mission
fitness would improve. Long and slow journeys contribute more patches, and
adjacent steps often contain similar terrain. A future fitting experiment should
consider that sampling imbalance instead of treating these as independent maps.

## Files
- Script: `searches/masks/inspect_teacher_masks.py`
- Usage guide: `docs/guides/teacher_mask_diagnostic.md`
- Recorded run: `results/masks/teacher_masks_20261104_223151_305122Z/`
- `terrain_patches.npz`: all patches and their four matching factors.
- `steps.csv`: patch indices, position, heading, active mode, and factors.
- `weakest_patches.csv`: the 100 lowest best-available factors.
- [[teacher_mask_usage.csv|Mask usage table]]
- [[teacher_mask_summary.json|Summary]]

![[teacher_weakest_patches.png]]

The images show actual centre-relative terrain values, not rover mask designs.
Colour scales differ per patch.

## Next investigation
The follow-up `inspect_mask_contribution.py` measures the best factor on each
recorded patch with all four masks, then with each mask removed in turn.

| Removed mask | Average loss of best speed factor | Largest loss on a patch |
|---|---:|---:|
| 0 | 0.025317 | 0.291879 |
| 1 | 0.003320 | 0.133972 |
| 2 | **0.001763** | 0.072493 |
| 3 | 0.004695 | 0.080903 |

Mask 2 has the smallest average unique contribution on these patches, so it is
a reasonable first candidate for a specialist redesign. This does not show that
replacing it improves mission fitness. Mask 0 has the lowest individual average
but the largest removal loss, illustrating why individual averages alone mislead.
Full results are saved as `mask_contribution.csv` in the recorded run folder.

Inspect representative poorly matched patches before choosing a mask change.
Then compare complete journeys with the unchanged candidate; better local
matching alone did not guarantee better missions in [[06 - Scaling one rover mask]].

[[Predictive steering]] · [[Fitness and fair comparisons]]
