---
type: experiment
tags: [rovers/experiment]
method: Matched original versus deadline-fitted forms; conv2 and steering adaptation
platform: Kaggle CPU
status: complete
outcome: no newly trained improvement; retain local records; target unmet
---

# 61 - Joint CNN and mask Kaggle results

[[00 - Start here|Project home]] · [[60 - Co-adapt masks and steering toward 30 samples]]

> [!important] Completion target
> **30/30 native collections and fitness <=2.10**. The campaign completed its
> budget without meeting that target. No new checkpoint replaces a local record.

## What ran

Three arms pair identical initial NN weights with original forms or forms from
100/300 deadline-aware mask-fit updates. Fresh native journeys are labelled
using current-form teacher advice. The NN drives; teacher turns do not override it.
Each arm learns conv2, state/hidden/recurrent weights and steering row 1:
7,385 values, 16-step windows, eight streams, Adam 0.0001, identical seeded
case/start schedules. Exported checkpoints at 100/300/500 updates drive all 30.
The form values stay fixed within each arm's controller-training stage.

## Actual mission results

Each cell shows **fitness / collected samples**. Lower fitness is better.

| Forms | Untrained starting candidate | 100 updates | 300 updates | 500 updates |
|---|---:|---:|---:|---:|
| Original | 2.301502 / 28 | 2.374141 / 25 | 2.310452 / 26 | 2.364377 / 25 |
| Deadline fit, 100 mask steps | 2.184913 / 28 | 2.207389 / 26 | 2.551453 / 22 | 2.625557 / 21 |
| Deadline fit, 300 mask steps | 2.138032 / 27 | 2.142627 / 27 | 2.214915 / 26 | 2.153531 / 26 |

All nine newly trained checkpoints worsen their starting mean fitness. None
increases collection. Extending this exact imitation setup is not justified by
these results. The result does not establish that all joint mask/control methods fail.

![[joint_kaggle_training.png]]

## Existing references and environment differences

| Same saved candidate | Local fitness / samples | Kaggle fitness / samples |
|---|---:|---:|
| Preferred deadline-form record | **2.184913 / 28** | 2.184913 / 28 |
| Deadline-form fitness record | **2.138032 / 27** | 2.138032 / 27 |
| Earlier joint 28-sample model | 2.185920 / 28 | **2.181894 / 28** |
| Earlier joint 27-sample model | 2.159913 / 27 | 2.173249 / 26 |

Kaggle uses Torch 2.11.0+cpu / NumPy 2.1.3; local uses Torch 2.14.1+cpu /
NumPy 2.5.4. Candidate fingerprints match exactly. Tiny numerical differences
can accumulate into changed trajectories, including a lost collection for the
last reference. The smaller Kaggle score for the earlier 28-sample model is a
fresh measurement of existing weights, not a newly learned improvement.

Keep local `best_deadline_28_2_184913.npy` as the collection choice and
`best_deadline_27_2_138032.npy` as the separate fitness choice. Kaggle's selected
28-sample file is identical to the preserved `best_joint_28_2_185920.npy`.

## Where the preferred rover still fails

These measurements are from its saved Kaggle routes, with no new simulations.

| Case | Movement steps | Final distance to sample | Net progress / travelled distance |
|---|---:|---:|---:|
| Map 2, Scenario 1 | 500 | 975.9 | 98.16% |
| Map 3, Scenario 3 | 500 | 670.4 | 98.74% |

Both are deadline failures hundreds of units away, and their closest point is
the final position. They are not late-stage loops around the sample. Almost all
travel contributes to progress, so eliminating detours alone cannot close the
gap at the current movement speeds. Higher speed from better forms, or a route
through faster-matching terrain, remains necessary. This does not prove the
current path is the fastest possible route.

The 300-step form candidate also loses Map 5, Scenario 5 at the map border,
despite ending within the sample radius: the simulator checks bounds before
collection. That is different from the two slow deadline cases.

## Decision and next useful work

Stop extending the same controller-copying recipe. Target actual timed progress
on the two missing cases while protecting the 28 successful collections. Form
proposals must close a meaningful speed/progress gap on native journeys; patch
matching and teacher-copying loss alone remain insufficient selection criteria.
Keep ordinary terrain in the data so a specialist improvement cannot silently
damage the other cases. A future proposal needs a clear full-mission comparison.

## Verification and provenance

- Original archive SHA256: `b184b6a47a665a9bbcfd648886f7c2d825379c84018e980bbe3a9e547b2025d2`.
- ZIP CRC and path checks pass; immutable raw files are imported under
  `results/kaggle/joint_target30_b184b6a47a66/raw/` and the ZIP is preserved beside them.
- The result manifest matches the exact uploaded package. Source-code hashes,
  parameter scope, bounds, native decoding and fingerprints pass.
- All **15 summary entries** contain 30 valid case scores with route-derived
  fitness and collection checks. These include the source reference and its
  duplicate original-arm initial observation, not 15 distinct candidates.
- All **three distinct selected independent confirmations** match scores and
  complete routes exactly. The exported best files match their selected candidates.
- No training or native simulations were repeated during this import audit.
- Sampled window losses are not fixed validation losses, so their first/last
  averages do not establish overfitting or diagnose a unique cause.
- [[joint_kaggle_results.json|Verified scores, failure geometry and provenance]].
- Audit tool: `searches/diagnostics/inspect_joint_kaggle_results.py`.

All results concern the 30 known challenge cases. No unseen-map claim is made.

## Speed-budget follow-up

Compare the actual active form with the best available form on each exact
recorded patch. Then use dynamic programming to find the best request/wait
schedule on that same observation sequence, obeying the eight-step cooldown,
the simulator's instantaneous argmax mode choice and the one-step movement delay.
The always-request replay reproduces all 30 recorded active/cooldown sequences.
The dynamic program also matches exhaustive 12-step request-sequence enumeration.

| Failed case | Actual mean factor | Ideal request timing on frozen observations | Best mask every step, ignoring cooldown | Estimated factor required |
|---|---:|---:|---:|---:|
| Map 2, Scenario 1 | 0.463 | 0.566 | 0.627 | 0.642 |
| Map 3, Scenario 3 | 0.518 | 0.601 | 0.655 | 0.640 |

Required speed assumes the same net-progress-per-travelled-distance efficiency.
Ideal request timing and instantaneous best-form values freeze the original
observations; changed speed would change future positions and patches. They are
optimistic diagnostic proxies, not achievable mission scores or feasibility proofs.

Timing has room to help, but its frozen-observation optimum still falls short
on both cases. A useful next proposal is **persistence-aware form fitting**:
reward a form for remaining useful over consecutive terrain patches during a
cooldown, rather than rewarding unrelated per-patch winners. Retain coverage
on all 30 known cases, test unchanged NN weights first to isolate the mask
change, and reject any proposed replacement that loses a retained collection.
Evaluate actual timed progress and full native missions before spending another
training budget. This new form objective has not been fitted or mission-tested yet.

[[native_speed_budget.json|Per-case speed factors and timing analysis]] ?
`searches/diagnostics/inspect_native_speed_budget.py`.
