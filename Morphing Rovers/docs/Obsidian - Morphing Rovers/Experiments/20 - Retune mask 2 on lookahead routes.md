---
type: experiment
tags: [rovers/experiment]
method: Small mask updates using lookahead-route terrain
kind: Mask experiment
scope: All 30 scenarios
platform: Local CPU
status: completed
outcome: Teacher retains original masks; network retains modified mask
baseline_fitness: 3.380890703201294
best_fitness: 3.3506561795870464
---

# 20 - Retune mask 2 on lookahead routes

[[00 - Start here|Project home]] · [[Experiment register.base|Experiment table]]

## Question
Does repeating the small mask-update method from [[18 - Compare mask updates and route lookahead]]
work better when its terrain comes from the improved routes recorded in
[[19 - Mask bottlenecks on lookahead routes]]?

## Method
Keep the same starting candidate, 16 proposals, and 5% movement toward an
individual difficult patch. Choose at most one patch per journey, visiting
maps round-robin. Only mask 2 can change. Use all 7,409 new-route patches to
decide whether each proposal improves average best-available group speed.

Freeze the four-step lookahead algorithm, then compare original and modified
masks on all 30 scenarios. Also compare the unchanged neural network with the
same network using the proposed mask. The steering algorithms are unchanged,
but actual paths can change when a new mask changes speed or planning choices.

## Patch screen
Accepted proposals: **4/16**.
Mean best-available speed improves from
**0.676685 to 0.698764**.

## Results
Lower fitness is better. Teacher scores are not exported-network scores.

| Policy | Original fitness | Modified fitness | Original collections | Modified collections |
|---|---:|---:|---:|---:|
| Frozen lookahead teacher | 1.738586 | 1.783107 | 28/30 | 28/30 |
| Actual neural network | 3.380891 | 3.350656 | 18/30 | 19/30 |

Local runtime: **6.91 minutes**.
The unchanged lookahead trajectories match the prior recording exactly.
Saved scores, collection counts, and unchanged non-mask parameters were checked.

## Decision
Teacher: retain **original masks**.
Actual network: retain **modified mask**.

Recorded matching is a proxy: it ignores future route changes, the active form
during cooldown, and the effect of changed observations on the neural network.
A gain in that proxy is not sufficient evidence for a better mission. This tests
one mask-update method and setting, not every possible mask design. These are
the same challenge scenarios, not unseen validation maps.

## Files
- Runner: `searches/diagnostics/compare_masks_and_routes.py --reference-teacher lookahead`
- Guide: `docs/guides/masks_vs_routes.md`
- Run: `results/masks/mask2_lookahead_updates_20261105_171752_582126Z/`
- `mask_search/trials.csv`: each patch proposal and screen decision.
- `mask_search/proposed_candidate.npy`: final screened proposal.
- `best_teacher_candidate.npy`: best mask design for use with the lookahead teacher.
- `best_network_candidate.npy`: best actual network, selected independently.
- Four scenario CSVs, four complete route JSONs, and six comparison pictures.
- [[lookahead_mask_trial_summary.json|Summary]] · [[lookahead_mask_trial_verification.json|Verification]]

![[lookahead_mask_trial_map3.png]]

[[Fitness and fair comparisons]] · [[16 - Terrain coverage of existing masks]]
