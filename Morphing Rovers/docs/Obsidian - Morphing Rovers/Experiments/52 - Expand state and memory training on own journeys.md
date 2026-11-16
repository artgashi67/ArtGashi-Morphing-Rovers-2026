---
type: experiment
tags: [rovers/experiment]
method: State/memory continuation versus own-journey label aggregation
kind: Matched checkpointed training
scope: 5321 trainable values; 25, 100 and 300 update checkpoints per arm
platform: Local CPU
status: complete
outcome: Best retained fitness 2.330892 with 25 collections
---

# 52 - Expand state and memory training on own journeys

[[00 - Start here|Project home]] · [[51 - Learn the state representation and recurrent weights]] · [[Training on the students own journeys]] · [[Imitation learning and loss]]

## Question

Experiment 51 unlocked the state-processing and recurrent weights and found
a new fitness record of **3.038392 / 20**. We now test whether that direction
benefits from more training, or from teacher-labelled examples on its own routes.

## Matched experiment

Both arms start from the same verified winner in each round. All **5,321**
trainable values belong to inp, lin3, lin4, recurr and the steering output row.
The masks, CNN, lin2, morph-output row and configuration remain fixed.

| Arm | Training examples |
|---|---|
| old_only | Original 11,192 working-rover observations |
| own_journey_mix | Half the loss from original examples, half from newly labelled starting-winner journeys |

The winner drives normally when collecting data. At every controller call, we
record what the unchanged teacher recommends; its recommendation is a label,
not an executed turn. The full route, collection outcome and fitness must match
the previously saved starting-winner run exactly. A separate no-teacher replay
checks states, input memories and output features while caching terrain inputs.

The teacher rule stays unchanged: predictive direct aim within **44 units** of
the sample, and four-step terrain advice farther away. New observations are not
automatically treated as correct actions. The network's actual command can be
wrong; the teacher supplies the desired command for that encountered situation.

Each dataset assigns equal total weight to every scenario. In the mixed arm,
there are 60 independent sequences: 30 old and 30 new. Each set contributes
half of the loss. The mixed arm sees more examples per update and therefore
costs more compute; this matches optimizer updates, not elapsed training time.

Both arms get a fresh Adam optimizer, learning rate **0.0001**, gradient norm
limit **1**, and memory-gradient truncation every **16 steps**. Saved checkpoints
at **25, 100 and 300 additional updates** each drive all 30 native scenarios.
Checkpoints within an arm share its continuing optimizer state. The initial
optimizer state from experiment 51 was not saved and is not restored.

Sensor inputs remain recorded during fitting; each model generates its own
memory along the recorded sequences. There are no gradients through movement
or simulator physics. All actual evaluations use the exported challenge NN,
without a teacher override.

## Results — 16 November 2026

Lower fitness is better. Collection is tracked separately.

| Round | Candidate | Mean scenario fitness | Collected |
|---|---|---:|---:|
| 1 | starting_winner | 3.038391622 | 20/30 |
| 1 | existing_collection_winner | 3.159890346 | 21/30 |
| 1 | old_only_25 | 2.897271872 | 19/30 |
| 1 | old_only_100 | 2.643939809 | 22/30 |
| 1 | old_only_300 | 2.474083368 | 24/30 |
| 1 | own_journey_mix_25 | 2.890819518 | 21/30 |
| 1 | own_journey_mix_100 | 2.652998002 | 20/30 |
| 1 | own_journey_mix_300 | 2.477848601 | 23/30 |
| 2 | starting_winner | 2.474083368 | 24/30 |
| 2 | existing_collection_winner | 3.159890346 | 21/30 |
| 2 | old_only_25 | 2.435931706 | 25/30 |
| 2 | old_only_100 | 2.464659774 | 23/30 |
| 2 | old_only_300 | 2.429620997 | 25/30 |
| 2 | own_journey_mix_25 | 2.489744592 | 23/30 |
| 2 | own_journey_mix_100 | 2.360708392 | 24/30 |
| 2 | own_journey_mix_300 | 2.331061836 | 27/30 |
| 3 | starting_winner | 2.331061836 | 27/30 |
| 3 | existing_collection_winner | 3.159890346 | 21/30 |
| 3 | old_only_25 | 2.350424465 | 25/30 |
| 3 | old_only_100 | 2.342343398 | 25/30 |
| 3 | old_only_300 | 2.364799893 | 25/30 |
| 3 | own_journey_mix_25 | 2.391580304 | 24/30 |
| 3 | own_journey_mix_100 | 2.352471932 | 25/30 |
| 3 | own_journey_mix_300 | 2.330891530 | 25/30 |

Best retained fitness: **2.330891530 / 25 collections**.
Best retained collection choice: **2.331061836 / 27 collections**.
Fitness reduction versus the starting **3.038392 / 20** checkpoint:
**23.29%**.
Total recorded runtime for these rounds: **30.92 minutes**.
Kaggle was not required.

## What the current teacher can do

A separate diagnostic executes the **exact current hybrid teacher rule**
directly, with these same masks. It scores **1.784244593** and
collects **28/30**. Its missed cases are **Map 2 Scenario 1, Map 3 Scenario 3**.
All 30 route scores and collection flags reconstruct correctly. Its runtime
is **2.82 minutes**, overlapping the third training round.

This is an external steering override, not an exported NN or an additional NN
fitness record. The retained 27-collection NN also misses Map 6 Scenario 5, which this
teacher collects. Therefore at least that additional NN miss has a demonstrated
teacher recovery with the same masks. We cannot conclude that mask changes
are required for every remaining failure. The teacher's two misses are observed
behaviour, not proof that those scenarios are unsolvable.

The unchanged morph row has a positive global lower bound for all final Tanh
feature vectors. Together with identical masks/configuration, this makes the
diagnostic rule applicable across these trained candidates; different NN
steering weights are ignored during the override. Labels and teacher behaviour
remain distinct from how the trained NN drives independently.

This **1.784245 / 28 hybrid-rule diagnostic** is separate from the earlier
four-step-only teacher reference of 1.738586 / 28. Their rules differ near the
sample; neither number should be presented as the saved NN's fitness.

[[state_memory_hybrid_teacher.json|Current teacher benchmark and provenance]]


## Verification and selection

All intended parameter gradients must be finite and nonzero. Exports check
allowed scope, bounds, masks/configuration and exact chromosome roundtrip.
Reloaded candidates must reproduce their fitted predictions exactly. Every
actual route's score and collection flag are independently reconstructed.

New selected fitness or collection records are saved, reloaded, and repeated
across another 30 journeys. Both per-case scores and complete routes must match
exactly. Old reference scores are reused only with recorded provenance; their
candidate files are preserved. Checkpoints are selected by actual mission
fitness, not training loss. The best checkpoint can precede the last one.

## Decision

The final round lowers fitness by only 0.0073% and loses 2 collections. Preserve both records and prefer 2.331062 / 27 as the practical choice. Stop this continuation/mixture recipe here. This stopping decision follows the observed tradeoff; it does not establish a limit for other training methods.

Protected fitness candidate: `baselines/best_state_memory_2_330892.npy`. The adjacent JSON provides hashes,
source, score, route and confirmation paths. The original 0.95 working reference
and every previous champion remain intact.

Recommended 27-collection candidate: `baselines/best_state_memory_2_331062.npy`. Its difference
from the strict fitness record is very small, while it retains two extra
collections. Keep both choices explicit instead of silently replacing one.

These are the 30 known optimization scenarios. Choosing among checkpoints on
these scenarios does not establish performance on unseen maps. Even an improving
training loss can accompany worse driving when early action changes alter all
later observations. If the mixed arm wins, that supports using those additional
encountered states; it does not isolate which trained layer caused the gain.

## Code and retained artifacts

Runner: `searches/predictive/expand_state_memory_training.py`.
Default checkpoints are 25, 100 and 300. `--source FILE.npy` uses a different
verified saved starting candidate with adjacent JSON provenance. Each fresh
round uses the original dataset plus that round's source journeys; it does not
claim to retain all intermediate rounds' datasets in one cumulative loss.
`--collect-only` stops after verified labels and terrain capture.
`--resume FOLDER` checks source/settings/code hashes, deterministically replays
training and reuses completed collection and evaluation checkpoints.

Each run saves `summary.json`, `comparison.csv`, `scenario_comparison.csv`,
training histories, candidate files, per-case checkpoints and confirmations.
`report.json` records which collections the selected rover gains or loses.
The last run's `campaign_summary.json` records the overall winners and stopping
decision across all three rounds. [[state_memory_expansion_campaign.json|Overall comparison and decision]].

### Round 1

Run: `results/predictive/state_memory_expansion_20261116_154032_006236Z`.

Collected **10,918** new examples. Runtime **10.75 minutes**.

[[state_memory_expansion_1_summary.json|Full comparison]] · [[state_memory_expansion_1_report.json|Winner and per-case interpretation]]

![[state_memory_expansion_1.png]]

### Round 2

Run: `results/predictive/state_memory_expansion_20261116_155200_550230Z`.

Collected **10,082** new examples. Runtime **9.96 minutes**.

[[state_memory_expansion_2_summary.json|Full comparison]] · [[state_memory_expansion_2_report.json|Winner and per-case interpretation]]

![[state_memory_expansion_2.png]]

### Round 3

Run: `results/predictive/state_memory_expansion_20261116_160255_291520Z`.

Collected **9,667** new examples. Runtime **10.20 minutes**.

[[state_memory_expansion_3_summary.json|Full comparison]] · [[state_memory_expansion_3_report.json|Winner and per-case interpretation]]

![[state_memory_expansion_3.png]]

