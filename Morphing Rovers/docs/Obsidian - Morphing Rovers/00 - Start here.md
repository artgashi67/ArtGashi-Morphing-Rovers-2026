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

> [!success] Final milestone
> [[64 - Final rover result and project delivery|Final delivery: 2.071405 / 28 samples]].

> [!important] Final performance
> Fitness **2.0714046478271486**, **28/30 collections**, independently repeated
> on Kaggle CPU. The score threshold is reached; the all-30 goal is not.

## Final reading order

1. [[Final project explained]]
2. [[Final function reference]]
3. [[Final results and limits]]
4. [[Final commands]]

The project is finalized. Research, reference code and the separate learning
build were preserved in verified local ZIPs before cleanup. The investigation
history below remains part of this learning notebook.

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

| Nonlinear comparison | Fitness choice: Starting NN at 3.087070 / 17 samples. Collection choice: Ordinary training at 3.139301 / 19 samples. | [[32 - Compare nonlinear example weights and hidden activation]] |

| Steering-fit audit | 11.47% raw-MSE fitting room; hidden/recurrent gradient training unexplored | [[33 - Diagnose output fitting and frozen layers]] |

| Direct-fit control | Better copying loss; worse driving at 4.045020 / 10 | [[34 - Test directly fitted steering on full journeys]] |

| lin4 training | Better copying fit; worse driving at 3.467306 / 15 | [[35 - Train lin4 and steering with recorded memories]] |

| lin4 near miss | Same-state teacher steering recovers in five steps; memory probe shows small mean shift | [[36 - Inspect a near-miss collection after lin4 training]] |

| Near-sample aggregation | Mixture beats matched continuation; reaches 3.235728 / 17; champions unchanged | [[37 - Train on near-sample states from lin4 journeys]] |

| Representation check | Near average error lower; 251 close-feature teacher-disagreement pairs | [[38 - Check distance scale and conflicting feature neighbours]] |

| Layer trace | Conv2 clipping and merged Sigmoid saturation measured; no causal driving test yet | [[39 - Trace similar features through the controller]] |

| Sigmoid scale test | Scale 0.9 collects 21 samples; retain separate fitness winner | [[40 - Test scales before the merged Sigmoid]] |

| Nearby Sigmoid scales | Scale 0.95 gives 20 collections with fitness close to original; separate winners retained | [[41 - Test nearby scales around 0.9]] |

| Selected working rover | Keep 0.95; two finer neighbouring scales are worse | [[42 - Continue from the scale 0.95 working rover]] |

| Second convolution | Three global scales including 0.5 worsen the working rover; less clipping alone does not help | [[43 - Test second-convolution strength on the working rover]] |

| Working-rover behaviour | Fast loops near the sample; weak approach turn in Map 6 Scenario 3 | [[44 - Inspect a near-target failure of the working rover]] |

| Controlled steering test | One corrected turn at movement 395 recovers collection on 396; matched state and memory | [[45 - Recover collection with one corrected approach turn]] |

| Approach weighting | Both matched output-only fits lose to the working rover and miss the verified correction | [[46 - Compare ordinary and stronger approach weighting]] |

| Fixed-feature fitting check | Optima still miss the critical target; enforcing it creates a measurable tradeoff | [[47 - Diagnose fitting room and the cost of one forced correction]] |

| Exact-fit actual journeys | Four exported steering fits tested on 120 full routes; separate winners retained | [[48 - Evaluate the four exact steering fits on actual journeys]] |

| Sequence learning | Sequence training does not beat the matched recorded-memory control on mission fitness. Neither saved champion is replaced. | [[49 - Compare recorded memories and sequence training]] |

| Direct mission-score search | Complete: selected 3.087070 / 17; no_improvement_within_budget | [[50 - Optimize steering by actual mission fitness]] |

| State and memory training | New fitness record 3.038392 / 20; saved winner independently repeated | [[51 - Learn the state representation and recurrent weights]] |

| State/memory expansion | Best retained 2.330892 / 25; checkpoint and own-journey comparison complete | [[52 - Expand state and memory training on own journeys]] |

| Terrain projection training | Learning lin2 does not beat the best matched control in this budget. Keep the separately selected fitness and collection choices. | [[53 - Learn the terrain projection lin2]] |

| CNN and morph requests | learn_conv2_100 establishes a verified fitness record of 2.314890 / 26. Keep 2.331062 / 27 as the collection choice; the three tested morph gates worsen missions. | [[54 - Learn convolution filters and test morph requests]] |

| Conv2 continuation | learn_conv2_300 improves the verified fitness record to 2.307824 / 27. Collection choice: 2.307824 / 27. | [[55 - Continue conv2 training with saved Adam state]] |

| Kaggle conv2 continuation | 500 wins; locally verified 2.300927 / 28 | [[56 - Continue conv2 on Kaggle]] |

| Native mask refinement | Four new candidates do not beat 2.300927 / 28; slow progress remains in two failures | [[57 - Refine masks on the 28-sample network]] |

| Mission-guided mask shapes | baseline; retained 2.300927 / 28 | [[58 - Search mask shapes using actual mission fitness]] |

| Broader terrain basis | baseline; retained 2.300927 / 28 | [[59 - Compare all terrain with difficult-only mask directions]] |

## Understand the pieces
- [[Algorithms in this project]] — where control, planning and optimization fit.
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

| Joint forms and steering | New verified records: 2.184913 / 28; 2.138032 / 27; target unmet | [[60 - Co-adapt masks and steering toward 30 samples]] |

| Kaggle joint CNN/forms | No new improvement; remaining failures are distant deadline misses | [[61 - Joint CNN and mask Kaggle results]] |

| Explicit algorithm comparison | DE versus random, equal budget; small verified native gain | [[62 - Differential Evolution versus random mask search]] |
