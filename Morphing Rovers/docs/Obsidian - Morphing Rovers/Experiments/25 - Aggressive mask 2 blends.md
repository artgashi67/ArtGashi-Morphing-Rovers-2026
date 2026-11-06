---
type: experiment
tags: [rovers/experiment]
method: Evaluate 25, 50, and 100 percent blends by full teacher mission fitness
kind: Mask and teacher comparison
scope: All 30 scenarios for each valid proposal
platform: Local CPU
status: completed
outcome: Reject all three larger blends; retain original teacher masks
baseline_fitness: 1.7385856906572978
best_fitness: 1.7385856906572978
---

# 25 - Aggressive mask 2 blends

[[00 - Start here|Project home]] · [[Experiment register.base|Experiment table]]

## Question

The selected 10% change in [[24 - Map 4 specialist mask trial]] improved
recorded matching but worsened full journeys. Would a more substantial change
create a useful specialist form? Test this by varying only blend strength.

## Controlled change

Keep the same source patch from Map 4, Scenario 2, step 34. Try **25%, 50%,
and 100%** blends. Every proposal starts from the original teacher mask 2:

```text
changed_mask = (1 - amount) * original_mask + amount * step_34_patch
```

The 100% proposal replaces mask 2 with the recorded patch itself. Keep all
three other forms, every neural parameter, and the four-step teacher fixed.
All three proposals satisfy the bounds; no clipping is needed.

## What makes this test different

Every valid proposal is driven on **all 30 scenarios**. Do not use patch
matching to select just one candidate for evaluation. The lowest mean full
fitness wins, with the unchanged reference included as an option.

Reuse the reference only after checking identical candidate, forecast horizon,
and library versions. All 90 proposed-mask journeys are fresh simulations.
These are the known challenge scenarios, not unseen validation terrain.

## Results

Lower fitness is better. Each proposal below completed all 30 scenarios.

| Mask-2 blend | Mean teacher fitness | Collections | Improved / worse / unchanged cases |
|---|---:|---:|---:|
| Original masks | **1.738586** | 28/30 | Reference |
| 25% | 1.792810 | 28/30 | 11 / 17 / 2 |
| 50% | 1.785671 | 28/30 | 11 / 16 / 3 |
| 100% | 1.793447 | 28/30 | 10 / 16 / 4 |

The 50% blend is the best new proposal, but its mean fitness is still about
2.71% higher than the original. All policies miss Map 2 / Scenario 1 and
Map 3 / Scenario 3. Total runtime: **7.54 minutes**.

### Map 4, Scenario 2

| Blend | Fitness | Movement steps | Path length | Mean movement per step |
|---|---:|---:|---:|---:|
| Original masks | 3.143729 | 71 | 262.517 | 3.697 |
| 25% | 3.458102 | 78 | 254.310 | 3.260 |
| 50% | 3.143729 | 71 | 256.678 | 3.615 |
| 100% | 3.143729 | 71 | 256.732 | 3.616 |

Equal fitness here means equal collection time, not identical trajectories.
The 50% and 100% proposals take slightly shorter paths, but their lower mean
movement speeds leave the number of steps unchanged.

## Decision

**Retain the original teacher masks.** Larger blending amounts toward this
particular source patch do not improve the full objective at the tested values.
The next shape experiment would need a different pattern or update direction;
this is only one line through the possible 121-value mask designs.

The actual network was not evaluated or trained in this experiment. Its retained
3.350656 candidate stays separate. Both previous champion files remain unchanged.

## Verification

- Exact 25%, 50%, and 100% formulas checked against the same original mask and source patch.
- Only the 121 mask-2 values change; all bounds pass without clipping.
- All 90 proposed-mask journeys finish; reference rows cover all 30 cases.
- CSV means and collection counts match the summaries.
- All trajectory arrays are finite and aligned; movement and turning limits pass
  within floating-point tolerance.
- Fitness reconstructed independently from routes agrees within 0.000001.
- The saved winner is identical to the original teacher candidate.
- Reference candidate and source patch hashes remain unchanged.

## Files

- Runner: `searches/masks/test_map4_aggressive_blends.py`.
- Run: `results/masks/map4_aggressive_20261106_111947_179401Z/`.
- `source_patch.npy`: the fixed source patch; `starting_teacher_candidate.npy`: original design.
- `baseline/`: reference scores and trajectories.
- `blend_25/`, `blend_50/`, `blend_100/`: each candidate, 30 scores, trajectories, and summary.
- `trials.csv` and `comparisons.csv`: aggregate and paired results.
- `best_teacher_candidate.npy`: retained teacher-input design, requiring the teacher steering override.
- `map4_comparison.png`: all five Map 4 scenarios across the reference and three proposals.
- [[aggressive_mask_summary.json|Summary]] · [[aggressive_mask_verification.json|Verification]].

This does not overwrite earlier champion files. A teacher score is not the
fitness of the saved candidate driving through its neural network alone.

![[aggressive_mask_map4.png]]

[[23 - Heading checks on difficult Map 4 terrain]] · [[Fitness and fair comparisons]]
