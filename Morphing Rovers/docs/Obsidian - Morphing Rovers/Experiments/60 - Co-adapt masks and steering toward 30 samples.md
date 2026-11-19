---
type: experiment
tags: [rovers/experiment]
method: Mask fitting followed by matched native-journey steering adaptation
platform: Local CPU; larger Kaggle follow-up prepared
status: local complete; Kaggle pending
outcome: 28 samples at 2.184913; completion target unmet
---

# 60 - Co-adapt masks and steering toward 30 samples

[[00 - Start here|Project home]] · [[59 - Compare all terrain with difficult-only mask directions]]

> [!important] Finish line
> An exported native rover must collect **30/30 samples** with mean fitness **<=2.10**.
> Lower fitness with all 30 is welcome. Teacher overrides and copying loss do not count.
> Independently repeat the saved candidate and check the public fitness entry point.

## Why change both?

Forms affect speed, movement endpoints, the next terrain observation and recurrent
state. Steering examples from the old forms may become unsuitable. We first fit
forms, then record the changed rover's own native journeys and ask the teacher
for advice at those exact states. The teacher labels examples; the NN still drives.
This is staged co-adaptation, not backpropagation through the entire simulator.

## Fit forms on all recorded terrain

All 484 form values learn from the 9,506 recorded native terrain patches. Each
scenario has equal base weight; missed cases receive weight 2 or 8. The objective
rewards best available and currently active speed, with coverage and drift penalties.
Unlike the earlier fixed-centre search, centre values can learn but stay positive.
The NN stays fixed in this proposal stage. Matching gains still need actual missions.

## Matched controller adaptation

All arms start with identical NN weights. Fresh labels use predictive aim within
44 units and the four-step terrain teacher farther away. Train state, hidden,
recurrent and steering weights: 5,321 parameters, Adam 0.0001, eight streams of
16 steps and identical seeded case/start schedules. The CNN stays fixed here.

| Forms | Before training | 100 updates | 300 updates |
|---|---:|---:|---:|
| Original control | 2.300927 / 28 | 2.328690 / 27 | 2.341763 / 25 |
| Fitted, missed-case weight 8 | 2.191230 / 28 | 2.159913 / 27 | 2.302916 / 25 |
| Fitted, missed-case weight 2 | 2.197285 / 27 | **2.185920 / 28** | 2.231959 / 25 |

Every entry is fitness / collections across all 30 native journeys. The
100-update weight-2 model changes both forms and steering, improving fitness
without increasing collection. More training hurts these particular models.
Independent saved-file repeats confirm both selected joint checkpoints.

![[joint_rover_adaptation.png]]

## Deadline-aware forms and current records

A further mask objective estimates required speed from initial distance, the
500-step deadline and the old route's net progress per travelled distance. This
is a fixed-route approximation, not a guarantee on a changed journey.

The 100-step proposal lets the diagnostic four-step teacher collect Map 2,
Scenario 1; the 300-step proposal instead recovers Map 3, Scenario 3. Neither
proposal recovers both with that teacher probe. Shorter two/three-step teacher
probes on the earlier forms recover neither, so keep the four-step advice.

| Native candidate | Fitness | Collected | Role |
|---|---:|---:|---|
| Deadline forms, 100 updates; original NN | **2.184913** | **28** | Preferred collection record |
| Deadline forms, 300 updates; original NN | **2.138032** | **27** | Separate fitness record |

Both records have exact independent all-30 score/route repeats and valid native
save/load exports. The 28-sample record improves fitness about **5.04%** over
2.300927, with no extra collections. **The project target is not met.**

Protected files: `baselines/best_deadline_28_2_184913.npy` and
`baselines/best_deadline_27_2_138032.npy`; adjacent JSON contains provenance.
Joint-training checkpoints and earlier baselines remain preserved.

## Next: let terrain-reading adapt too

The prepared Kaggle comparison pairs the same starting NN with original forms
and the two deadline-fitted form sets. Each arm can learn conv2 as well as
state/memory/steering: **7,385 parameters**. The first convolution, lin2,
activations and morph-request output row stay fixed. Checkpoints are 100, 300
and 500 additional updates; every export drives all 30 native cases.

Fresh runtime references and observations prevent mixing local and Kaggle
scores. Collection count takes priority, then fitness; a separate fitness leader
is kept. Selected leaders receive independent repeats. The run can stop early
when 30/30 and <=2.10 are verified, or finish its budget without meeting the target.

Upload `kaggle/packages/rover_joint_target30.zip` as Dataset **rover-joint-target30**.
Import `docs/kaggle/kaggle_joint_target30.ipynb`, attach the Dataset, choose CPU,
then **Save Version > Save & Run All**. Download `joint_rover_results.zip`.
The companion Python cell also works if the Dataset is automatically extracted.

Package checks passed: two real CNN optimizer updates for all three forms,
nonzero finite conv2 gradients, reconstruction of actual terrain images,
parameter scope, and exact exported predictions. ZIP/extracted input discovery
and notebook code matching also passed. **No larger Kaggle performance run has
been started.** All mission results concern the 30 known cases, not unseen maps.

## Evidence and implementation

- [[joint_rover_results.json|Local scores, target, provenance and repeat checks]]
- [[joint_cnn_setup_check.json|Portable CNN mechanics checks]]
- `searches/predictive/fit_joint_rover_masks.py`: form proposals and teacher probes.
- `searches/predictive/adapt_steering_to_masks.py`: fresh examples, sequence training and native evaluation.
- `searches/predictive/joint_cnn_kaggle.py`: portable package and runtime comparison.
- `docs/guides/joint_mask_steering.md` and `docs/guides/joint_target30_kaggle.md`: detailed workflow.

Simulator physics and original baseline files are unchanged. Completed local
runs retain their actual code snapshots; later optional-CNN changes do not
rewrite the provenance of the earlier fixed-CNN experiment.

## Follow-up results received

The Kaggle run completed and was audited on 19 November 2026. None of its nine
newly trained checkpoints improves its own starting fitness. Local records stay
selected; see [[61 - Joint CNN and mask Kaggle results]] for the complete table,
runtime differences and remaining failure geometry.
