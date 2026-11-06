---
type: experiment
tags: [rovers/experiment]
method: Observe teacher labels on an unchanged NN route and test steering takeovers
kind: Lost-collection diagnostic
scope: Map 1 Scenario 2 only
platform: Local CPU
status: complete
outcome: Teacher corrects the lost collection even after takeover at step 400
---

# 30 - Teacher steering recovers a lost NN collection

[[00 - Start here|Project home]] · [[29 - Protect coverage while changing individual mask cells]]

## Question

The latest saved NN improves mean fitness to 3.087070 but collects 17 samples,
compared with 19 for the previous 3.350656 checkpoint. Here we inspect one lost
collection: **Map 1, Scenario 2**. The other losses are Map 1, Scenario 4 and
Map 3, Scenario 4. Map 3, Scenario 1 is a gained collection.

Can the four-step teacher offer useful steering corrections at states the NN
actually visits, using the same current masks and the same total deadline?

## Result

| Steering policy in this case | Collection | Movement steps | Final distance | Case fitness |
|---|---|---|---|---|
| Previous NN checkpoint | Yes | 479 | 5.320 | 2.840027 |
| Current NN checkpoint | No | 500 | 59.966 | 3.066961 |
| Teacher from the start | Yes | 301 | 0.159 | 1.782444 |
| NN first 249 steps; teacher from step 250 | Yes | 370 | 1.221 | 2.192406 |
| NN first 399 steps; teacher from step 400 | Yes | 445 | 5.692 | 2.638017 |

The collection radius is 6. The current NN's closest recorded point is its
final point, about 60 units away. No movement segment crosses the collection
radius and then escapes before the endpoint check. This case is a deadline
miss, not an overshoot through the sample.

The teacher recovers even when it receives control only at step 400. The new
masks can therefore reach this target before the deadline with useful steering
corrections. This does not prove every individual teacher command is optimal.

## What the comparison isolates

Only steering changes in the teacher controls. They retain the current candidate's
four masks, neural weights, recurrent update, and NN morph-request mechanism.
The simulation still moves along the old heading before turning. Mode choices
and later recurrent states can change naturally as different steering changes
the visited terrain. Total time remains limited to 500 movement steps.

At each takeover, position, heading, active mode, cooldown, the nine state inputs,
and the 40-value input memory match the observed NN state exactly. The NN prefix
is also identical across every saved route field. The late teacher does not get
a fresh start, reset memory, new speed, or extra time.

## Why the current NN loses this case

The previous and current NN mean speed factors are very similar: **0.431163**
and **0.432063** on their own routes. The current rover travels **2376.35** units
and still misses; the previous rover travels **2271.80** units and collects.
Steering affects both route efficiency and the terrain encountered. Teacher
steering from the start follows a shorter 2031.10-unit path with higher mean
speed, 0.613441. We have a concrete steering improvement opportunity here;
the measurements do not assign every lost timestep to one cause.

## Observing the teacher before applying it

A forward hook records the current NN's actual commands and asks the four-step
teacher for advice at that exact state. It returns `None`, leaving the NN's
action unchanged. The resulting route matches the old cached NN route exactly.

There are **500 observed calls**. Mean absolute command disagreement is
**28.36 degrees**; 291 calls differ by more than 22.5 degrees. Disagreement alone
would not prove the teacher is useful, which is why the takeover controls matter.

## Recorded examples

`observed_examples.npz` contains:

| Array | Shape | Meaning |
|---|---|---|
| `features` | (500, 40) | Current recurrent output, the features fed to the final output layer |
| `states` | (500, 9) | Actual scalar state inputs to the controller |
| `input_memories` | (500, 40) | Hidden memory entering each call |
| `teacher_targets` | (500,) | Four-step teacher advice at each NN state, normalized to [-1, 1] |
| `student_commands` | (500,) | NN commands actually executed on the observed route |

Passing the saved features through the unchanged final output layer reproduces
the recorded NN commands within 0.000000954. These are diagnostic
examples from one case. They are not an all-scenario training dataset, and no
optimizer or backpropagation was run.

## Code and evidence

- Runner: `searches/diagnostics/diagnose_lost_sample.py`.
- `observe_student`: collect advice without altering the NN route.
- `takeover`: replay the NN prefix, verify the state/memory, then override steering.
- `describe`: compute distance, path length, speed and possible skipped crossings.
- Run: `results/teacher/lost_sample_20261106_142213_453099Z/`.
- `student_vs_teacher.csv`: per-step advice, actual action and state measurements.
- `teacher_from_1_routes.json`, `teacher_from_250_routes.json`, `teacher_from_400_routes.json`: actual controls.
- [[lost_sample_teacher_summary.json|Summary]] · [[lost_sample_teacher_verification.json|Verification]].

```powershell
.\.venv\Scripts\python.exe "Morphing Rovers/searches/diagnostics/diagnose_lost_sample.py"
```

![[lost_sample_teacher_diagnostic.png]]

## Next step

Collect current-NN journeys across all 30 scenarios and label those states with
the four-step teacher. Then test a small imitation-learning update while holding
the masks fixed, selecting checkpoints by complete fresh journeys and keeping
the collection count visible. Older direct-teacher labels use a different policy;
do not assume they can be mixed indiscriminately with the new labels.

These takeover results are external-teacher controls on one known scenario,
not an improved exported neural network or a new all-scenario score. The saved
NN fitness checkpoint remains **3.087070 / 17 samples**; the previous 19-sample
checkpoint and established teacher references remain preserved.
