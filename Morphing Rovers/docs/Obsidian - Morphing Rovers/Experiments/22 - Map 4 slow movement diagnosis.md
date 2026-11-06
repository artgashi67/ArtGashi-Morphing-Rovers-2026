---
type: experiment
tags: [rovers/experiment]
method: Record all four speed factors before each movement step
kind: Teacher diagnostic
scope: Map 4, Scenario 2
platform: Local CPU
status: completed
outcome: All four masks are slow on all 60 slow patches at the observed headings
---

# 22 - Map 4 slow movement diagnosis

[[00 - Start here|Project home]] · [[Experiment register.base|Experiment table]]

## Question

The four-step teacher collects all five samples on Map 4. Scenario 2 has its
worst fitness, 3.143729. Is the rover slow because it uses the wrong form, or
because all four forms give poor speed on the terrain it encounters?

## What we recorded

Run the unchanged four-step teacher on Map 4, Scenario 2. Before each step,
score all four masks on the **same rotated terrain patch and heading**.
Record active mode, morph request, cooldown, and steering. After the run,
check the actual movement, mode changes, and cooldown against those records.

Movement speed is measured **before** switching the mode. A switch accepted
on this step affects subsequent movement, not the speed already calculated.
The diagnostic respects that ordering instead of labelling a switching step
as an unexplained use of the wrong mask.

## Results

| Measurement | Result |
|---|---:|
| Fitness | 3.143729 |
| Sample collected | Yes |
| Movement steps | 71 |
| Active speed below 50% of maximum | 60 steps |
| Even the best of four below 50% | **60 steps** |
| Mean active speed factor | 0.336129 |
| Mean best-available speed factor on those same patches | 0.351166 |
| Morph requested | 71/71 steps |
| Accepted mode switches | 8 |
| Path length | 262.517 units |
| Initial straight-line distance | 244.932 units |

The mean best-minus-active gap is about **0.0150**, or 1.50 percentage points
of maximum speed. This average compares forms on the recorded patches; it is
not the result of driving a different policy.

Using a descriptive gap cutoff of 0.05, seven steps have a larger gap:
six during cooldown and one on an accepted switching step. Those counts
can overlap with the all-masks-slow category. There are no missing morph
requests. A different best-mode ID can still mean a tiny speed difference.

## What this tells us

On every slow step in this journey, switching to another existing mask would
still leave speed below 50% **at that position and heading**. The existing forms
provide weak matching there. Missing morph requests do not explain this run.

This does not establish that changing the masks is the only solution.
The terrain patch rotates with the rover heading: another heading or nearby
route may give better matching. We have not tested such alternatives here.
The diagnostic also does not measure how much time a different switch policy
could recover, because changing speed changes later positions and decisions.

## Next question

At a few of the worst patches, does changing the heading improve the speed
available from these same four masks? Check that before fitting a new mask
or changing the teacher. This separates weakness at the current heading from
terrain that remains difficult across headings.

## Verification and files

- Runner: `searches/diagnostics/inspect_scenario_modes.py`.
- Default: Map 4, Scenario 2; optional `--map` and `--scenario` use 1-based numbers.
- Run: `results/teacher/scenario_modes_20261106_104856_336110Z/`.
- `steps.csv`: one row per step with all four speed factors and diagnostic categories.
- `terrain_patches.npz`: all 71 patches and their four speed factors.
- `routes.json`: actual journey; `source_candidate.npy`: unchanged input design.
- `mode_diagnostic.png`: route, mask speeds, modes, and cooldown.
- [[map4_mode_summary.json|Summary]] · [[map4_mode_verification.json|Verification]].

The movement distances match the pre-switch active speeds. Recorded mode and
cooldown transitions match simulator rules. Candidate genes remain unchanged.
The new journey reproduces the earlier local recording. No network was trained
and no mask was modified; retained champions remain unchanged.

![[map4_mode_diagnostic.png]]

[[19 - Mask bottlenecks on lookahead routes]] · [[21 - Larger-view waypoint teacher]]
