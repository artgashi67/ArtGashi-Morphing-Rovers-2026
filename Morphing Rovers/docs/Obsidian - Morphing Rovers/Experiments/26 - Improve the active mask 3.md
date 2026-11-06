---
type: experiment
tags: [rovers/experiment]
method: Repeat the step-34 blends on mask 3 instead of mask 2
kind: Active-form mask comparison
scope: All 30 teacher scenarios per proposal
platform: Local CPU
status: completed
outcome: Reject all three mask-3 proposals; retain original teacher masks
baseline_fitness: 1.7385856906572978
best_fitness: 1.7385856906572978
---

# 26 - Improve the active mask 3

[[00 - Start here|Project home]] · [[Experiment register.base|Experiment table]]

## Why test another form?

In [[25 - Aggressive mask 2 blends]], only mask 2 changed. That form was chosen
for its small unique contribution, which is a replacement strategy. Improving
a form already doing difficult work is another strategy.

On the original Map 4 / Scenario 2 journey, step 34 uses **mask 3**, with
**seven cooldown steps** remaining. A better mask 2 cannot immediately replace
it at that recorded state. Improving mask 3 can affect its movement speed
without waiting for a switch.

The original journey's slow steps are distributed as follows:

| Active mode | Slow steps |
|---|---:|
| 0 | 18 |
| 1 | 18 |
| 2 | 8 |
| 3 | 16 |

Indices are zero-based: mask 3 is the fourth form. Counts describe the recorded
route; they do not prove that one form is the best optimization target.

## Controlled test

Keep the exact same starting teacher candidate, source patch from step 34,
blend strengths **25%, 50%, 100%**, and four-step teacher settings. This time,
change only mask 3. Mask 2 stays at its original **teacher** values; the saved
3.350656 network uses a different retained mask-2 design and is not part of this test.

Each proposal starts fresh from the original mask 3. All valid proposals run
on all 30 scenarios and are ranked by mean full mission fitness. The reference
is reused only when candidate, horizon, and library versions match.

Changing the mask from the beginning can alter earlier modes and steering.
The new journey may reach a different position and active mode by step 34,
so the fixed-state benefit does not guarantee a faster full journey.

## Results

Each proposal completed all 30 scenarios. Lower fitness is better.

| Mask-3 blend | Mean teacher fitness | Collections | Improved / worse / unchanged cases |
|---|---:|---:|---:|
| Original masks | **1.738586** | 28/30 | Reference |
| 25% | 1.799033 | 28/30 | 7 / 19 / 4 |
| 50% | 1.800673 | 28/30 | 9 / 15 / 6 |
| 100% | 1.836851 | 28/30 | 5 / 19 / 6 |

Total runtime: **6.99 minutes**. Both missed samples remain Map 2 / Scenario 1
and Map 3 / Scenario 3. The unchanged reference is reused after verifying the
same candidate and library versions; all 90 proposal journeys are fresh.

### Direct comparison with mask 2

The same source candidate, patch, amounts, teacher, and library versions are
used in both experiments:

| Blend | Change mask 2 | Change mask 3 |
|---|---:|---:|
| 25% | 1.792810 | 1.799033 |
| 50% | 1.785671 | 1.800673 |
| 100% | 1.793447 | 1.836851 |

At these amounts, changing mask 3 performs worse than changing mask 2.
All six proposals perform worse than the original teacher masks.

### What happened to the targeted patch?

At the **exact original step-34 patch and heading**, test mask 3 directly with
the simulator's speed function:

| Form | Speed factor |
|---|---:|
| Original mask 3 | 0.133642 |
| 25% blend | 0.630011 |
| 50% blend | 0.974226 |
| 100% blend | 1.000000 |

The intended local improvement is real. Full replacement matches that source
patch exactly. This is a fixed-patch calculation, not a journey result.

On the actual Map 4 / Scenario 2 journeys:

| Blend | Fitness | Movement steps | Path length |
|---|---:|---:|---:|
| Original masks | 3.143729 | 71 | 262.517 |
| 25% | 3.458102 | 78 | 254.416 |
| 50% | 3.458102 | 78 | 258.072 |
| 100% | 3.143729 | 71 | 263.738 |

The new routes and mode sequences can differ before the source location.
An improvement at one fixed state does not establish faster travel through
the later sequence of states. The test does not isolate which changed
decisions caused each full-journey regression.

## Decision

**Retain the original teacher masks.** Improving the form active in the original
recording is a reasonable local idea, but these three constant-mask designs do
not improve full mission fitness. This tests one source pattern and three
amounts, not the whole space of four-mask designs.

A next design study needs a broader set of terrain patterns and full mission
selection. Existing masks, the four-step teacher algorithm, and the saved
3.350656 network remain unchanged. No actual-network evaluation or training
was performed here.

## Verification

- Mask 2 remains original; only the 121 mask-3 values change.
- Each exact blend starts from the same original mask, and all bounds pass.
- Source candidate and patch match the mask-2 experiment and remain unchanged.
- All scenario rows are complete and unique within each arm.
- Summary means and collection counts match the CSVs.
- Route arrays are finite and aligned; movement and turning limits pass within
  floating-point tolerance.
- Independently reconstructed fitness agrees within 0.000001.
- The saved best teacher candidate is identical to the original reference.

## Files

Use the existing runner:

```powershell
.\.venv\Scripts\python.exe "Morphing Rovers/searches/masks/test_map4_aggressive_blends.py" --mask-index 3
```

- Run: `results/masks/map4_aggressive_mask3_20261106_115147_211420Z/`.
- `source_patch.npy` and `starting_teacher_candidate.npy`: fixed inputs.
- `baseline/`, `blend_25/`, `blend_50/`, `blend_100/`: scores and complete routes.
- `best_teacher_candidate.npy`: retained input design for the teacher override.
- `trials.csv` and `comparisons.csv`: every proposal and paired scenario result.
- `map4_comparison.png`: teacher routes on Map 4.
- `mask2_vs_mask3.csv`: paired whole-run comparison by blend amount.
- `source_patch_response.json`: local speed factors on the exact source patch.
- [[active_mask3_summary.json|Summary]] · [[active_mask3_verification.json|Verification]].

![[active_mask3_map4.png]]

[[24 - Map 4 specialist mask trial]] · [[Fitness and fair comparisons]]
