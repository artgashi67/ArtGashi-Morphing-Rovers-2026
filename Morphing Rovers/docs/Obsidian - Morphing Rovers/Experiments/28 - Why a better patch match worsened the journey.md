---
type: experiment
tags: [rovers/experiment]
method: Offline saved-route comparison and same-state teacher reconstruction
kind: Mask and navigation diagnostic
scope: 30 saved route pairs; detailed Map 4 Scenario 2
platform: Local CPU
status: complete
outcome: Mask specialization loses coverage and changes forecast decisions
---

# 28 - Why a better patch match worsened the journey

[[00 - Start here|Project home]] · [[26 - Improve the active mask 3]]

## What we investigated

The mask-3 25% blend matches the selected step-34 patch much better, yet full
teacher fitness worsens from **1.738586 to 1.799033**. Both collect 28/30.
This diagnostic reuses all saved routes and scores. No new rover journeys,
search trials, neural training, or candidate changes were performed.

## Finding 1: the changed mask loses useful terrain coverage

At each original route position, hold the heading and active mode fixed, then
score both designs on the exact same terrain patch.

| Same baseline movement states | Count |
|---|---|
| Changed design is faster | 215 |
| Changed design is slower | 1,032 |
| Unchanged, within the 0.000001 speed-factor tolerance | 6,162 |

The first two groups are the 1,247 baseline steps that used mask 3. On those
same states its mean speed factor falls **0.658874 → 0.251501**. The other masks
were not modified. This is strong evidence that specializing mask 3 toward this
one patch sacrifices its previous useful matches elsewhere.

These fixed-state numbers are hypothetical speeds, not another simulated journey
or an estimate of recoverable time. A real rover can choose different modes and
visit different positions. Actual full scores remain the selection criterion:
**7 scenarios improve, 19 worsen, 4 remain unchanged**.

## Finding 2: steering changes before mask 3 becomes active

In Map 4, Scenario 2, the first different command occurs at **step 8**.

| At the common state before movement step 8 | Original | Changed design |
|---|---|---|
| Active movement mode | 1 | 1 |
| Speed factor | 0.266895 | 0.266895 |
| Current movement vector | Same | Same |
| Teacher turn | Approximately 0° | −22.5° |

The current speed is identical because mask 1 is unchanged. The four-step teacher
also considers future mask choices and speeds. Changing mask 3 changes that
forecast, so the teacher selects a different turn even before mask 3 is active.
The same-state reconstruction reproduces the original recorded command within
0.000000124 normalized-command units at all five inspected states.

The simulator moves along the old heading, then turns. Therefore:

1. Step 8: same movement, different turn.
2. Step 9: headings differ, so rotated terrain patches, speeds, and movement differ.
3. Positions first separate after movement step 9.
4. The first different active movement mode appears at step 11.

At original step 34, the changed mask would increase speed from **13.36% to 63.00%**
if placed at that exact baseline state. However, its real journey has already
diverged: it does not necessarily encounter that patch in the same state.

## Actual outcome on Map 4, Scenario 2

| Measure | Original | Changed design |
|---|---|---|
| Movement steps | 71 | 78 |
| Path length | 262.52 | 254.42 |
| Mean actual speed factor | 0.336129 | 0.296522 |
| Fitness, lower is better | 3.143729 | 3.458102 |

The changed journey is slightly shorter but slower overall. Distance alone
does not explain time to reach the sample. Both journeys collect the sample.
This diagnosis does not prove which single forecast error caused all seven
extra steps; it identifies the first decision change and the measured outcome.

## How the code checks this

- Load the saved candidates, full scores, and routes.
- Read positions and headings before each movement. The recorded mode at that
  point supplies this step's speed, even if a switch is accepted during the step.
- Verify movement distance equals `11 * speed_factor`, within float tolerance.
- Recover each turn from the change in heading divided by the 45° turn limit.
- Compare both designs on the same baseline patches, without moving a rover.
- Replay the original network calls at recorded states to recover the morph
  request; compare a few teacher decisions at identical physical states.

## Files and picture

- Runner: `searches/diagnostics/diagnose_mask_route_changes.py`.
- Results: `results/teacher/mask_route_changes_20261106_131903_697671Z/`.
- `scenario_comparison.csv`: all 30 saved route comparisons.
- `selected_actual_steps.csv`: both actual focused journeys, step by step.
- `same_baseline_patches.csv`: isolated mask comparison at baseline states.
- `same_state_teacher_probes.json`: movement vectors, remaining vectors, commands.
- [[mask_route_changes_summary.json|Full summary and verification]].

```powershell
.\.venv\Scripts\python.exe "Morphing Rovers/searches/diagnostics/diagnose_mask_route_changes.py"
```

![[mask_route_changes.png]]

## Decision

Keep the established teacher and saved-network champions. The all-mask batch
in [[27 - Small then aggressive blends on every mask]] remains pending on Kaggle.
This evidence supports judging mask changes across their useful terrain coverage
and resulting journeys. One improved terrain patch is not enough to select a mask.
