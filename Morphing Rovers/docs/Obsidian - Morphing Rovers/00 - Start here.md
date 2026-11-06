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
> Individual mask-2 cell changes improve saved-controller fitness from
> **3.350656 to 3.087070 locally** (7.87% lower). Collections change
> **19/30 → 17/30**, so both checkpoints are preserved.
> [[29 - Protect coverage while changing individual mask cells|Results, method, and tradeoff]].

> [!important] Saved network and teacher are separate
> Best saved candidate by fitness: **3.087070 / 17 samples**.
> New higher-collection checkpoint: **3.139301 / 19 samples** (update 100).
> Earlier **3.350656 / 19** is preserved in the history.
> Four-step teacher: **1.738586 / 28 samples**, with its original masks.
> The teacher's steering override is not an exported neural-network result.

## Right now
[[31 - Learn four-step teacher steering on NN journeys|The first four-step imitation update is complete]].
Neither trained checkpoint beats the starting NN's full fitness of 3.087070. Keep its 17-collection checkpoint. Separately preserve update 100: **3.139301 / 19 collections**. It recovers Map 1, Scenario 2 and improves on the earlier 3.350656 / 19-collection NN by 6.31% in fitness. This is a useful higher-collection alternative, while 3.087070 remains the fitness winner.
Only 41 steering-output parameters were trainable; masks and earlier layers
stayed fixed. The 25/100-update exports were compared on full journeys.
Teacher diagnostics and higher-collection checkpoints remain separate.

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

| Map 4 diagnosis | Scenario 2: all four masks are slow on all 60 slow steps at the observed headings | [[22 - Map 4 slow movement diagnosis]] |

| Heading checks | 52/60 slow positions stay below half speed across all sampled headings; investigate a mask trial | [[23 - Heading checks on difficult Map 4 terrain]] |

| Targeted mask trial | Better matching, worse missions; reject the selected Map 4 specialist proposal | [[24 - Map 4 specialist mask trial]] |

| Aggressive blends | Full testing of 25%, 50%, and 100% changes still retains the original teacher masks | [[25 - Aggressive mask 2 blends]] |

| Active-form trial | Mask 3 matches the source patch better but full missions worsen; retain original masks | [[26 - Improve the active mask 3]] |

| Individual mask phases | Completed: original teacher wins fitness; 2% mask 3 collects 29 samples | [[27 - Small then aggressive blends on every mask]] |

| Explain the rejection | Fixed-state speed losses and the first changed teacher decision | [[28 - Why a better patch match worsened the journey]] |

| Coverage-protected cell search | NN fitness improves to 3.087070; collections fall to 17 | [[29 - Protect coverage while changing individual mask cells]] |

| Lost collection | Teacher takeover at step 400 collects at 445 with the same masks and deadline | [[30 - Teacher steering recovers a lost NN collection]] |

| Four-step imitation | Fitness winner unchanged at 3.087070 / 17; new higher-collection alternative 3.139301 / 19 | [[31 - Learn four-step teacher steering on NN journeys]] |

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
