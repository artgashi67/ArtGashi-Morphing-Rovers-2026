---
type: "concept"
tags: ["rovers/concept"]
---

# Why small changes can cause large score changes

[[00 - Start here|Project home]]


## A journey feeds back into itself
A small steering change affects position. This changes the next observation,
which can change the next command, and so on. Recurrent memory evolves along
that changed journey too.

Collection thresholds, time limits, and map boundaries can change the score sharply.

## Evidence
- [[03 - Hidden-bias sensitivity]]: a tiny bias change disrupted a successful journey.
- [[05 - Paired steering-bias search]]: smaller changes did not consistently
  produce smaller score changes.

This does not prove that every small change is harmful or that the baseline is optimal.

## Consequence
Inspect full journeys and per-scenario outcomes, not just the size of the
parameter change. See [[Fitness and fair comparisons]].
