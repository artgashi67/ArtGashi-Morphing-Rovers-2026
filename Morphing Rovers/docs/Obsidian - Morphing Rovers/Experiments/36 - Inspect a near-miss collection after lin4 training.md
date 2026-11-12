---
type: experiment
tags: [rovers/experiment]
method: One lost-case path inspection, identical-state teacher recovery and forced-path memory probe
kind: Diagnostic; no training
scope: Map 3 Scenario 5
platform: Local CPU
status: complete
outcome: lin4 misses at 8.37 units; teacher takeover from step 239 collects in five steering steps
---

# 36 - Inspect a near-miss collection after lin4 training

[[00 - Start here|Project home]] · [[35 - Train lin4 and steering with recorded memories]]

## Result

The trained rover gets close enough for a recoverable final approach, but misses
the collection circle and eventually wanders away. Collection requires an
endpoint within **6 units**. Its closest endpoint is **8.37 units**, at step 238.

| Controller | Scenario fitness ↓ | Movement steps | Final distance | Collected |
|---|---|---|---|---|
| Source NN | 4.475101 | 231 | 3.28 | True |
| lin4 NN | 11.406169 | 500 | 97.50 | False |
| Teacher takeover at step 239 | 4.708584 | 243 | 5.24 | True |

Teacher steering starts at the trained NN's identical physical state and memory
before movement 239. It collects at step **243**, after **five teacher-controlled
steps**, with the same masks, network weights, morph-request policy and deadline.
This is an external diagnostic override, not an improved saved NN checkpoint.

## What the paths show

- The source NN collects at step 231, finishing 3.28 units from the sample.
- The lin4 NN comes within 8.37 units at step 238, then finishes 97.50 units away
  after 500 steps. Its path length is 1,927 units versus the source's 958.
- Around the near miss, the teacher repeatedly recommends +45-degree turns.
  At step 239 the trained NN requests **24.46 degrees**
  while the teacher recommends **45 degrees** at the same state.
- Movement happens before the new turn is applied: the first takeover movement
  endpoint is identical. The steering change affects subsequent movements.
- Neither saved NN path crosses the collection radius between endpoints without
  collecting. This case is not an endpoint-only detection skip.
- Spatial paths first differ after movement 2.
  The approach is already different before the final miss; this is not evidence
  that all earlier turns were correct.

Recovering from this exact near-miss state demonstrates that steering can finish
the collection with the existing design. It does not prove masks are irrelevant
to other scenarios or that teacher steering is optimal.

## Did recorded-memory training explain it?

We held the source path's terrain and rover-state observations fixed. For the
trained NN, compare using source-recorded previous memories with carrying its
own newly generated memory across that forced observation sequence. The proposed
turns were **not executed**, so these are not new journey scores.

| Memory comparison on the source observation sequence | Degrees |
|---|---:|
| Mean command difference caused by switching memory inputs | 1.48 |
| Maximum command difference | 4.06 |
| Teacher disagreement with source-recorded memory | 28.65 |
| Teacher disagreement with trained carried memory | 28.61 |

This probe does not show a large average command change or worsening teacher
agreement from carrying the trained memory on this source sequence. Small changes
can still matter near the collection boundary, and the probe does not reproduce
the failed NN's physical path. Memory mismatch remains possible, but this is not
evidence that it is the main cause of this lost collection.

## Next question (not executed)

Can we teach stronger final-approach corrections on the states the trained NN
actually visits, while retaining the examples that preserve its earlier behaviour?
That is a targeted own-journey training question. Avoid changing masks or adding
more trainable layers before deciding how to test it. Any new training would still
need full 30-case NN evaluation; success on this one near miss is insufficient.

## Files and checks

- Runner: `searches/diagnostics/inspect_lin4_lost_collection.py`.
- Run: `results/teacher/lin4_lost_collection_20261110_174031_599302Z/`.
- `lin4_vs_teacher.csv`: teacher advice observed on the unchanged failed NN path.
- `observed_examples.npz`: saved features, state, input memories and teacher targets.
- `fixed_path_memory_probe.csv`: forced-observation comparison, commands not executed.
- `teacher_recovery_routes.json`: externally steered recovery journey.
- All cached failed-NN route fields reproduce exactly during observation.
- Prefix position, heading, mode, cooldown, state and memory agree before takeover.
- All three scores and collection flags reconstruct from saved paths.
- Source input reconstruction reproduces its saved features exactly.
- No parameters or masks changed. Existing saved winners remain unchanged.
- [[lost_lin4_collection_summary.json|Full diagnostic summary]].

![[lost_lin4_collection.png]]
