---
type: experiment
tags: [rovers/experiment]
method: Coordinate search with coverage gains and protected-match loss penalties
kind: Mask improvement
scope: 7409 recorded patches; four independent searches; two full teacher and NN trials
platform: Local CPU
status: complete
outcome: New fitness champion; collection count declines
---

# 29 - Protect coverage while changing individual mask cells

[[00 - Start here|Project home]] · [[28 - Why a better patch match worsened the journey]]

## Result

The actual saved neural controller improves from **3.350656 to 3.087070**
(7.87% lower fitness), using the mask-2 cell adjustments. Neural
weights and biases are unchanged. Sample collections decline **19 → 17**.
Keep both checkpoints: the new candidate wins the challenge fitness comparison;
the previous checkpoint retains more collections. Lower mean fitness is not a
claim of improvement on every metric or every scenario.

| Design | Four-step teacher fitness | Teacher samples | Actual NN fitness | NN samples |
|---|---|---|---|---|
| Previous checkpoint for each policy | 1.738586 | 28 | 3.350656 | 19 |
| Mask 2 cell changes | 1.766463 | 28 | 3.087070 | 17 |
| Mask 3 cell changes | 1.755239 | 28 | 3.497511 | 18 |

The teacher retains its original masks. Teacher and NN baselines have different
mask-2 values, so the same small coordinate **deltas** are applied to each
policy's existing checkpoint. We do not replace the NN champion's existing
mask-2 improvement with the teacher's starting mask.

## Why this method

The earlier mask-3 blend matched one selected patch better but lost useful
terrain coverage. A mask should cover a useful range of terrain alongside the
other three forms. This experiment explicitly penalizes losing existing matches.

## What the code does, in order

1. Load the original four-step teacher candidate and its 7,409 saved terrain
   patches, existing speed factors, active modes, and scenario IDs.
2. Use scenarios 1–3 of each map for coordinate search (18 cases). Set aside
   scenarios 4–5 (12 cases) to screen each final proposal.
3. Start a fresh independent search for each mask. Leave its centre fixed and
   visit its other 120 values in seeded shuffled order.
4. For a value, test current value −0.02 and +0.02 from the same current mask.
   Accept only an eligible improvement. Make a second pass at ±0.005.
5. Score best-of-four terrain coverage, give extra weight to difficult patches,
   and penalize losses where this mask was active or uniquely best.
6. Reject large protected-patch or per-scenario losses. Give scenarios equal
   weight so long journeys do not dominate the average.
7. Check each final proposal with the simulator's actual scalar speed function
   on all 7,409 patches and screen its held scenarios.
8. Drive the eligible proposals on all 30 teacher cases. Separately add their
   cell deltas to the saved NN champion and drive it on all 30 cases.
9. Keep teacher and network winners by their full mean fitness. Reload and
   reevaluate the new saved network candidate to verify the exported file.

This is coordinate search. Values change in response to measured comparisons;
the neural controller is not trained during this experiment.

## Screening rules

Higher screen objective is better:

```text
coverage gain + 0.5 × difficult-coverage gain − 2 × protected-speed loss
```

A protected patch is one where the original mask was active or uniquely best.
The guards limit a protected patch's loss to 0.02 speed factor, a scenario's
protected mean loss to 0.002, and a scenario's mean coverage loss to 0.001.
These are chosen experimental settings, not optimality guarantees. The old
damaging 25% mask-3 blend fails these guards on both splits despite increasing
overall best-of-four matching. That is why checking only the coverage average
was insufficient.

The held cases are known challenge cases, not unseen validation maps. Selecting
among the four proposals also uses those held-case scores. Protection on fixed
recorded patches does not guarantee protection on the rover's changed routes.

## What changed

- Masks 0 and 1: no coordinate changes accepted under these settings.
- Mask 2: 105 changed cells, 131 accepted coordinate updates across two passes.
- Mask 3: 108 changed cells, 171 accepted updates.
- Each final cell moved by at most about 0.025. Four proposals are independent;
  they are not combined into one four-mask update.

## Verification

- Accepted update histories reconstruct the saved proposals exactly.
- Other masks and neural parameters remain unchanged in each trial.
- Final proposals match the scalar simulator's speed formula within 0.000000225.
- All 120 new case scores are reconstructed independently from saved routes.
- The new exported NN chromosome round-trips through `Rover` exactly.
- Fresh saved-file evaluation gives **3.087069750**, matching the reported score.
- Baseline results were reused; identical completed candidates are not rerun.

## Files

- Runner: `searches/masks/search_mask_coverage.py`.
- Plain-language method: `docs/guides/mask_coverage_search.md`.
- Run: `results/masks/mask_coverage_20261106_133215_245804Z/`.
- `best_network_candidate.npy`: new fitness checkpoint, 3.087070 / 17 samples.
- Previous checkpoint: `results/masks/mask2_lookahead_updates_20261105_171752_582126Z/best_network_candidate.npy` (3.350656 / 19).
- `best_teacher_candidate.npy`: unchanged teacher reference.
- `mask_0/` through `mask_3/`: independent proposals and coordinate histories.
- `network/`: actual NN trials, candidates, checkpoints, scores, and routes.
- `mission_comparisons.csv`: paired per-case changes for both policies.
- [[coverage_screen_summary.json|Screen summary]] · [[coverage_teacher_summary.json|Teacher results]] · [[coverage_network_summary.json|NN results]] · [[coverage_verification.json|Verification]].

## Pictures

![[coverage_mask_cell_changes.png]]

![[coverage_mission_comparison.png]]

## Next interpretation

The score gain establishes that small mask-cell changes can help the saved NN.
It does not establish a universally better form: sample collection fell and the
teacher did not improve. Keep the score and collection tradeoff visible in the
next comparison. The independent all-mask Kaggle blend study remains separate.
