---
type: "concept"
tags: ["rovers/concept"]
---

# Training on the students own journeys

[[00 - Start here|Project home]]


## A possible next method
Training only on the baseline's positions can leave the student unprepared for
the situations caused by its own turns.

1. Train on the initial examples.
2. Let the student drive.
3. Ask the teacher for suggestions at the student's actual positions.
4. Add those examples to the existing dataset.
5. Retrain and compare mission fitness.

The teacher labels the student's situations; it need not take control.

## Status
One aggregation round is now implemented and tested in
[[11 - Own-journey aggregation]]. Local fitness improved from 6.251583 to
5.106116, and sample collections increased from 5 to 7. The round added both new
examples and training updates, so it does not isolate their individual effects.

This is a form of dataset aggregation, often called DAgger. It addresses how a
policy's actions affect its future observations. It does not guarantee an
improvement; the teacher, inputs, and ability to fit the suggestions still matter.

## Connections
Motivation: [[08 - Single-scenario imitation]].
Useful teacher: [[09 - Predictive teacher validation]].
Current experiment: [[10 - All-scenario imitation]].

[Ross, Gordon, and Bagnell - original paper](https://arxiv.org/abs/1011.0686)
