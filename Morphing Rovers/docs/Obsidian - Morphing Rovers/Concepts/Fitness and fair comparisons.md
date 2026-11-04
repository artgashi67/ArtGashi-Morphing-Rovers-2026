---
type: "concept"
tags: ["rovers/concept"]
---

# Fitness and fair comparisons

[[00 - Start here|Project home]]


## What the score means
The scenario runner returns:
- `d`: remaining distance / original distance, or zero when the sample is collected.
- `T`: the time measure / straight-line maximum-speed travel time.
  Failures and boundary exits use the maximum-time penalty.

$$f = (1+d)T$$

Lower is better. The challenge averages all 30 scenario scores.

Example: `d=0.5` and `T=3` give `(1+0.5)*3 = 4.5`.
A percentage decrease in fitness is not the same percentage increase in speed.

## Compare within one environment
The saved baseline scored about **6.649377 locally** and **6.641085 on Kaggle**.
The cause remains unconfirmed. Compare each trial with a baseline evaluated in
the same environment. Keep candidate files, settings, and software versions.

See [[02 - Multi-seed output search]].

## A convenient metric can disagree with the goal
- Patch matching improved while mission fitness worsened:
  [[06 - Scaling one rover mask]].
- Copying error improved while the fresh journey worsened:
  [[08 - Single-scenario imitation]].

## Explain it yourself
> [!question]- Why can lower MSE coexist with worse fitness?
> MSE measures copying on saved examples. Fitness measures the whole journey,
> including the new situations caused by the student's own actions.
