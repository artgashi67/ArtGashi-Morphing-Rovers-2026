---
type: experiment
tags: [rovers/experiment]
method: Small mask-2 blends toward separated difficult patches with a broader matching screen
kind: Mask and mission comparison
scope: All 30 scenarios; proposals from Map 4 Scenario 2
platform: Local CPU
status: completed
outcome: Reject selected proposal for both teacher and actual network
baseline_fitness: 1.7385856906572978
best_fitness: 1.7385856906572978
---

# 24 - Map 4 specialist mask trial

[[00 - Start here|Project home]] · [[Experiment register.base|Experiment table]]

## Question

[[23 - Heading checks on difficult Map 4 terrain]] identified 52 positions
where all four forms remain slow across the sampled headings. Can a controlled
change to one mask improve the four-step teacher's missions?

## What changed

Use **mask 2**, which had the smallest average unique contribution in the
recorded lookahead routes. Keep the other three masks and every network
parameter fixed.

Choose four difficult source patches at recorded steps **57, 34, 18, and 10**,
with centers separated by at least 22 units. This reduces repeated trials on
almost identical neighboring observations. Try three amounts per patch:
**2%, 5%, and 10%**, giving 12 proposals.

Every proposal starts from the original teacher mask:

```text
trial_mask = (1 - amount) * original_mask + amount * terrain_patch
```

For example, amount 0.10 means 90% original values and 10% patch values.
The changes do not accumulate between proposals. Bounds are checked.

## Patch screen

Score each proposal on all 52 difficult patches and all 7,409 patches from the
earlier full lookahead-route recording. Keep the best difficult-group result
whose broader average best-of-four speed does not decrease. Individual patches
can still worsen; the screen protects an average, not every patch.

Selected proposal: **10% blend toward step 34**.

| Recorded group | Original best-of-four mean | Proposed mean |
|---|---:|---:|
| 52 difficult patches | 0.250229 | 0.304970 |
| 7,409 broader patches | 0.676685 | 0.692353 |

The original mask norm is 13.7614; the proposed norm is 16.2851.
The largest changed entry differs by 4.48255. Only the 121 mask-2 genes change.

## Full mission results

Lower fitness is better. Both policies are tested on all 30 known challenge
cases; these are not unseen validation maps. The actual-network baseline is
the current **3.350656** candidate, not the older 3.380891 checkpoint.

| Policy | Retained masks fitness | Proposed mask fitness | Retained collections | Proposed collections |
|---|---:|---:|---:|---:|
| Four-step teacher | **1.738586** | 1.801788 | 28/30 | 28/30 |
| Actual network | **3.350656** | 3.819973 | 19/30 | 16/30 |

Teacher: 7 scenarios improve, 21 worsen, and 2 are unchanged.
Network: 18 improve and 12 worsen; the size of the regressions outweighs the
gains. For example, network Map 4 / Scenario 5 worsens from 1.951227 to 14.988975,
despite collecting in both cases.

The unchanged teacher reference is reused only after verifying identical
candidate, horizon, and library versions. Both network arms and the modified
teacher are simulated freshly. Total run time: **5.23 minutes**.

## Target journey: Map 4, Scenario 2

| Teacher measurement | Original | Proposed mask |
|---|---:|---:|
| Fitness | 3.143729 | 3.368281 |
| Movement steps | 71 | 76 |
| Path length | 262.517 | 256.870 |
| Mean movement distance per step | 3.697 | 3.380 |

The teacher's path becomes slightly shorter but slower. Its new states and
decisions differ from the recorded states used by the patch screen.

The network improves on this particular journey, from 6.871294 to 5.523981
(154 to 124 steps), but its full 30-case average worsens.

## Decision and lesson

**Reject the selected proposal for both policies. Keep both existing champions.**
Weak matching is a real observation; that does not make every mask update a
successful fix. Best-of-four scores on fixed patches omit the actual active
mode during cooldown and the later paths created by changing speed and planning.
This experiment does not isolate which interaction caused each regression.

Only the screen's winning proposal received full mission evaluation. The result
does not establish that all 12 proposals would fail. For a next search, use full
mission fitness to select among shortlisted proposals; use recorded matching as
a cheap screen rather than the final objective. A specialist improvement on Map 4
must also be checked against regressions elsewhere.

## Files and verification

- Runner: `searches/masks/test_map4_specialist_mask.py`.
- Run: `results/masks/map4_specialist_20261106_110645_494212Z/`.
- `patch_trials.csv`: all 12 proposals and their patch scores.
- `screen_summary.json`: selected patch/amount and screen settings.
- `proposed_candidate.npy`: rejected trial, kept for reproducibility.
- `starting_teacher_candidate.npy` and `starting_network_candidate.npy`: separate references.
- `best_teacher_candidate.npy` and `best_network_candidate.npy`: copies of the retained references.
- Four scenario CSVs and route JSONs; `comparisons.csv`: every paired case.
- `plots/map_4.png`: original/proposed teacher routes on Map 4.
- [[map4_specialist_summary.json|Summary]] · [[map4_specialist_verification.json|Verification]].

All 120 scenario rows are complete and unique within each arm. Scores and
collections agree with the summary and recorded endpoints. Fitness reconstructed
from routes agrees within 0.000001. Movement and turn limits pass within
floating-point tolerance. Bounds, exact blend, unchanged non-mask genes, and
correct retained candidates were checked. Earlier champion files are unchanged.
No neural-network training was performed.

![[map4_specialist_mask_change.png]]

![[map4_specialist_map4.png]]

[[Fitness and fair comparisons]] · [[20 - Retune mask 2 on lookahead routes]]
