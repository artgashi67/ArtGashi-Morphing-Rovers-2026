---
type: experiment
tags: [rovers/experiment]
method: Saved-example distance bins and exact cross-scenario nearest-neighbour comparison
kind: Offline representation diagnostic
scope: 11229 four-step labels on source NN states; no new training or journeys
platform: Local CPU
status: complete
outcome: Near errors lower on average; 251 close-feature pairs with teacher gaps at least 22.5 degrees; missing information not proven
---

# 38 - Check distance scale and conflicting feature neighbours

[[00 - Start here|Project home]] · [[37 - Train on near-sample states from lin4 journeys]]

## Questions and results

**Are teacher-command errors generally worse near the sample?** Not on average
in this dataset. Compare near (at most 44 units) and far (more than 44) within the
same **21 scenarios**, giving each scenario equal weight:

| Source NN teacher-command disagreement | Mean |
|---|---:|
| Near | 23.74 degrees |
| Far | 26.37 degrees |

Only 7 of those 21 cases have larger average error near.
Individual final-approach mistakes can still decide collection, as experiment 36
showed. An average error and the consequence of one critical turn are different
measurements. These numbers are command differences from teacher recommendations,
not angular errors to the target or journey fitness.

The closest bin (at most 11 units) has 31.81 degrees case-averaged disagreement,
but only 49 observations across 19 cases. This is a small, unevenly sampled
subset, not evidence that every approach is generally worse near its sample.

**Do similar features receive different teacher commands?** Yes. Find each
observation's exact nearest 40-feature vector from another scenario. Use raw
feature Euclidean RMS, without rescaling each neuron. At RMS at most 0.02:

- 638 observations have a close cross-scenario neighbour.
- 384 of those neighbour queries have teacher-command gaps at least 22.5 degrees.
- Deduplicating unordered pairs gives **251 pairs** with that disagreement.
- There are **zero exactly duplicated feature vectors** in the dataset.

For example, Map 4 Scenario 3 step 226 and Map 5 Scenario 3 step 179 have feature
RMS difference **0.01115**. The teacher recommends **+22.5 degrees**
and **-45 degrees**, respectively. The source NN proposes approximately
**-1.33 degrees** and **-3.32 degrees**.

This makes the current representation/readout worth inspecting. Approximate
feature proximity does not prove that information is absent, that a nonlinear
decoder cannot separate the examples, or that the teacher actions are uniquely
required. Planner labels can change abruptly or have multiple acceptable actions.

## What distance normalization does

The nine-value state contains `distance / original_distance`, not the original
distance as a separate scalar. Original journey distances range from
**244.93 to 3481.74 units** here. A relative value of 0.05
would correspond to roughly **12.25 to 174.09 units**,
depending on the journey's original scale.

That establishes ambiguity in this one scalar, not necessarily in the complete
NN input. Terrain and memory also reach the network, and history might encode
scale. The state-only nearest-neighbour check found 8 pairs with close nine-value
states, relative distance within 0.001, and at least a twofold physical-distance
ratio. Those comparisons omit terrain/history; many are initial states where
relative distance is 1 and memory is zero. They do not prove the source of a failure.

## What data were used

All **11,229 observations** come from the fixed 3.087070 source NN's recorded
journeys and the same four-step teacher. Do not pool embeddings from different
trained feature-producing networks as if they shared one representation.

The chart also applies the 100-update output row to the same source features.
Those are fixed-observation counterfactual commands; they are not the separate
3.139301 / 19 network's actual journey errors. Its feature-producing parameters
are unchanged, so this particular comparison is valid on the recorded inputs.

## Conclusion and possible next check

The general claim that near-sample average copying error is higher is not
supported by this matched-case comparison. Distance normalization is a real
property of the inputs, but its causal role in the failures remains unproven.

The strongest new clue is close feature vectors with widely different teacher
labels. A focused next diagnostic could follow a few such pairs through the
state and terrain pathways to see where differences shrink, before deciding
which additional layer to train. No input-format change, new fitting, network
training, simulator journey or candidate promotion was performed here.

## Files and checks

- Runner: `searches/diagnostics/inspect_steering_representation.py`.
- Run: `results/predictive/steering_representation_20261110_180245_949921Z/`.
- `error_by_distance.csv`: counts, represented cases, step and case averages.
- `within_case_near_far.csv`: matched comparisons, avoiding case-mixture bias.
- `close_feature_teacher_disagreements.csv`: 251 deduplicated illustrative pairs.
- `similar_state_different_distance.csv`: state-only scale examples.
- `neighbour_indices.npz`: indices, distances and per-observation measurements.
- Joined features, targets and case IDs exactly match their per-case files.
- Saved source commands reconstruct within 0.000001073.
- Every neighbour comes from another scenario; 32 query distances independently
  match brute-force search.
- [[steering_representation_summary.json|Summary, selected pairs and limitations]].

![[steering_representation.png]]
