---
type: project
tags:
  - rovers/project
aliases:
  - Morphing Rovers
---

# Morphing Rovers

My engineering notebook: understand the controller, test changes, and retain the
evidence behind each decision.

[[01 - How to use these notes|How this works]] · [[Project map.canvas|Visual map]] · [[02 - Learning questions|My questions]]

> [!success] Current milestone
> Direct predictive steering improved all 30 scenarios:
> **6.6494 → 2.3620**, with **27/30 samples collected**.
> [[09 - Predictive teacher validation|Open the evidence and route plots]].

> [!important] Saved network vs direct teacher
> The fixed baseline is **6.649377 locally** and about **6.641085 on Kaggle**.
> All-scenario imitation produced a saved network scoring **6.257537 on Kaggle**.
> One own-journey aggregation round improved the student locally from
> **6.251583 to 5.106116**, collecting **7/30 samples**.
> The 1,000-epoch student is now our best tested network: **4.999583 on Kaggle**,
> **5.005036 locally**, collecting **8/30 samples**.
> **2.361953** belongs to direct teacher steering, evaluated locally.

## Right now
[[12 - Thousand-epoch imitation|Review the 1,000-epoch result and local comparison]].
The proposed next step is collecting own-journey examples from this stronger
student, then testing another aggregation round.

## Experiment register
This table reads the properties at the top of the experiment notes.

![[Experiment register.base]]

> [!tip]- If the table does not render
> Enable **Bases** under Settings → Core plugins. The linked history below also
> works as a normal index.

## Follow the investigation
| Stage | What we learned | Evidence |
|---|---|---|
| Output search | Random changes can improve the example | [[01 - Output-layer hill climbing]] |
| More trials | No further improvement in these batches | [[02 - Multi-seed output search]] |
| Sensitivity | Tiny changes can disrupt journeys | [[03 - Hidden-bias sensitivity]] |
| Steering search | Single parameters and paired steps did not help here | [[04 - Single steering parameter]], [[05 - Paired steering-bias search]] |
| Masks | Better patch matching did not mean better missions | [[06 - Scaling one rover mask]] |
| Mask DE | No improvement in this four-variable search | [[07 - Differential evolution of mask scales]] |
| Imitation | Lower copying error did not improve one fresh journey | [[08 - Single-scenario imitation]] |
| Teacher | The direct rule drives much better | [[09 - Predictive teacher validation]] |
| Current | All-scenario training improved fitness by 5.8 percent; room remains | [[10 - All-scenario imitation]] |
| Own journeys | Aggregate old and student examples, then train again: local fitness 5.106116 | [[11 - Own-journey aggregation]] |
| Longer training | 1,000 epochs: Kaggle 4.999583; local 5.005036; 8 samples | [[12 - Thousand-epoch imitation]] |

## Understand the pieces
- [[Chromosome and output layer]] — which numbers define the design?
- [[Fitness and fair comparisons]] — what counts as an improvement?
- [[Predictive steering]] — how do we calculate a suggested turn?
- [[Hooks and recording]] — how do we observe or replace commands?
- [[Imitation learning and loss]] — how do examples change weights?
- [[Why small changes can cause large score changes]] — why the sensitivity?
- [[Training on the students own journeys]] — a possible next method.

## Open questions
This is a live search of unfinished questions.

```query
tag:#rovers/questions task-todo:/.+/
```

## Add the next milestone
Use [[Experiment template|the experiment template]]. Record the question, change,
results, decision, and a connection to the idea that explains it.

Your original pasted note is preserved in [[Original experiment log]].
