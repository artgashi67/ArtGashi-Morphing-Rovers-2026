---
type: experiment
tags: [rovers/experiment]
method: Compare four mask speeds across sampled orientations at fixed positions
kind: Terrain and heading diagnostic
scope: Map 4, Scenario 2
platform: Local CPU
status: completed
outcome: Most slow positions remain difficult across the sampled headings
---

# 23 - Heading checks on difficult Map 4 terrain

[[00 - Start here|Project home]] · [[Experiment register.base|Experiment table]]

## Question

[[22 - Map 4 slow movement diagnosis]] found 60 slow steps where all four masks
give below-half speed. Would another heading make the existing forms work well,
or are these patches still difficult across orientations?

## Method

Keep each of the 71 recorded positions fixed. From its original 89 x 89 terrain
observation, extract the 11 x 11 mode patch at 24 orientations spaced by 15
degrees, plus the exact bearing to the target. Test all four original masks.

Keep three comparisons separate: all sampled headings; headings within 45
degrees of the recorded orientation; and headings within 45 degrees of the
target bearing. Also record projected progress toward the target so fast
sideways or backwards movement is not mistaken for a useful route.

This does **not** turn or drive a rover. A same-position heading change is a
hypothetical comparison. In the actual simulator the rover moves before turning,
so it cannot immediately use these speeds at the same position. Best-mask scores
also ignore cooldown. Sampled directions are not a continuous optimum search.

## Results

Among the original **60 slow positions**:

| Check | Positions reaching at least half speed |
|---|---:|
| Any sampled heading and mask | 8/60 |
| Within 45 degrees of the recorded heading | 3/60 |
| Within 45 degrees of the target bearing | 3/60 |

**52/60 remain below half speed at every sampled heading.** The three groups
above can overlap and should not be added together.

Mean speed factors over those same 60 slow positions:

| Comparison | Mean speed factor |
|---|---:|
| Recorded active mask and heading | 0.255604 |
| Best mask at recorded heading | 0.271557 |
| Best mask and heading within 45 degrees | 0.310490 |
| Best mask and any sampled heading | 0.356884 |
| Best mask and heading in target-facing sector | 0.305669 |

These averages exclude the 11 fast steps, unlike note 22's whole-journey means.
They are same-position comparisons, not fitness results from changed journeys.

## A concrete example

At **step 57**:

- Best speed at the recorded heading: **0.129742**.
- Best within 45 degrees: **0.134164**.
- Best across all sampled headings: **0.141616**, at a 135-degree offset.

That last heading faces largely away from the target. The best sampled forward
progress actually comes from pointing almost directly at the target, giving
about 1.43 units per step. Changing orientation alone offers little help here.

## Decision

Testing a targeted mask change is justified. The existing forms still match
most of these patches poorly across the sampled orientations. This does not
prove that a nearby route could not avoid them, nor that a new mask will improve
full missions.

For the next trial, keep three masks fixed and make a controlled change to one
form using difficult terrain evidence. Check group matching first, then run all
30 scenarios. Nearby recorded patches overlap, so they are not 52 independent
terrain types. Do not replace the retained candidate based only on this patch
diagnostic. Earlier mask experiments show why full journey checks matter.

No masks or weights changed here. The established teacher and actual-network
champions remain unchanged.

## Files and verification

- Runner: `searches/diagnostics/inspect_scenario_headings.py`.
- Source recording: `results/teacher/scenario_modes_20261106_104856_336110Z/`.
- Run: `results/teacher/scenario_headings_20261106_105844_598373Z/`.
- `positions.csv`: one row per recorded position, with the best results for each comparison.
- `heading_samples.csv`: all 1,775 orientation samples, each with four mask scores.
- `heading_patches.npz`: patches, speed factors, and the regular heading offsets.
- `persistent_slow_current_heading_patches.npz`: 52 difficult patches at their
  recorded headings, existing mask scores, and original step numbers for a future trial.
- `heading_comparison.png`: speed heatmap and per-position comparison curves.
- `difficult_heading_curves.png`: individual mask curves for three difficult positions.
- [[map4_heading_summary.json|Summary]] · [[map4_heading_verification.json|Verification]].

Current-heading speeds reproduce the original data within 0.000001. Independent
full-observation rotations and the smaller local crop agree within 0.000001 in
speed factor. The input candidate is unchanged; CSV and saved arrays agree.

![[map4_heading_comparison.png]]

[[16 - Terrain coverage of existing masks]] · [[20 - Retune mask 2 on lookahead routes]]
