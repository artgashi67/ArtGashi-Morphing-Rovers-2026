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
> Mask tuning on the new-route recordings improved actual-network fitness from
> **3.380891 to 3.350656 locally**, with collections rising from
> **18/30 to 19/30**.
> [[20 - Retune mask 2 on lookahead routes|Open the paired comparison]].

> [!important] Saved network vs direct teacher
> Our best tested saved network scores **3.350656 locally**, collecting **19/30**.
> The direct teacher scored **2.361953 locally**, collecting **27/30**.
> The teacher's commands were supplied directly; that score is a diagnostic,
> not an exported neural-network result. See [[09 - Predictive teacher validation]].

## Right now
[[21 - Larger-view waypoint teacher|Full larger-view teacher comparison]].
The waypoint method is rejected: Kaggle fitness **2.111872 vs 1.738586**,
with both collecting 28/30. It worsens 29 scenarios and improves one, while
taking 5.83 times as much computation. Inspect planner/follower behavior on
one costly journey before proposing another route-planning change.
The saved network remains **3.350656 / 19 samples** and the established lookahead
teacher remains **1.738586 / 28 samples**. No new network was trained.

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
| Two-method comparison | Own-journey training wins: 3.556707 and 15 samples | [[13 - Compare longer training and own journeys]] |
| Next round | Copying improved but mission fitness worsened; keep 3.556707 | [[14 - Own Journey Round 2]] |
| Learning rates | 0.0001 wins: 3.380890 and 18 samples; lower copying loss alone does not win | [[15 - Learning rate comparison]] |

| Mask coverage | All four forms contribute; record terrain where even the best form is slow | [[16 - Terrain coverage of existing masks]] |

| Average terrain mask | Averaging difficult patches improved matching but worsened journeys; retain original | [[17 - Average difficult terrain for mask 2]] |

| Masks vs routes | Local lookahead improves the teacher; keep network results separate | [[18 - Compare mask updates and route lookahead]] |

| New-route diagnostics | Recalculate mask contribution on lookahead routes; identify slow aligned sections | [[19 - Mask bottlenecks on lookahead routes]] |

| New-route mask trial | Repeat small mask updates using the lookahead recordings; verify full missions | [[20 - Retune mask 2 on lookahead routes]] |

| Larger local road | Reject waypoints: 2.111872 vs 1.738586, both 28 samples; retain four-step teacher | [[21 - Larger-view waypoint teacher]] |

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
