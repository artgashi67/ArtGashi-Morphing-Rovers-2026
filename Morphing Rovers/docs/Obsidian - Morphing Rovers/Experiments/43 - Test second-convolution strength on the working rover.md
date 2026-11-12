---
type: experiment
tags: [rovers/experiment]
method: Scale conv2 weights and bias by 0.9, 1.1 and a stronger 0.5 on independent copies of the 0.95 working rover
kind: Actual saved-network journeys; no training
scope: 90 new journeys across three conv2 trials; reference sweeps reused
platform: Local CPU
status: complete
outcome: All three conv2 scale trials worsen fitness and collection count; keep the working rover and existing winners
---

# 43 - Test second-convolution strength on the working rover

[[00 - Start here|Project home]] · [[42 - Continue from the scale 0.95 working rover]] · [[39 - Trace similar features through the controller]]

## What we tested and why

The earlier trace found substantial clipping after the second convolution.
Test whether a small change in this layer's strength improves actual journeys:

```python
x = conv2(x)
x = hardtanh(x)
```

Hardtanh clips values outside [-1, 1]. Multiplying both `conv2.weight` and
`conv2.bias` by one factor makes the pre-activation response approximately
`scale * conv2(x)` (float32 rounding aside). Test **0.9** and **1.1**, each from
the same scale-0.95 working candidate. Kernel sizes, channels and layer shapes
stay fixed; only 2,048 weights and 16 biases change.

The earlier lin2/lin3 0.95 adjustment remains in both trials. This is a different
layer and factor. The source masks, other weights/biases and activation codes
are retained. No gradient training or teacher steering override is used.

## Results

| Candidate | Mean fitness (lower is better) | Collections | Evaluation |
|---|---|---|---|
| Original fitness winner | **3.087070** | 17/30 | Reused |
| Working 0.95 rover | **3.099549** | **20/30** | Reused |
| Existing collection winner | 3.159890 | **21/30** | Reused |
| Working rover, conv2 × 0.9 | 3.223476 | 17/30 | 30 new |
| Working rover, conv2 × 1.1 | 3.229069 | 18/30 | 30 new |
| Working rover, conv2 × 0.5 (follow-up) | 3.945864 | 15/30 | 30 new |

All three changes are worse than the working rover on fitness and collection count.
The 0.9 trial improves 13 individual case scores and worsens
17; the 1.1 trial improves 17 and worsens
13. Individual improvements are insufficient to win the overall comparison.

## Clipping and interpretation

On the **same ten deliberately selected source observations**, the fraction of
conv2 outputs clipped by Hardtanh is:

| conv2 factor | Clipped values |
|---|---|
| 1.0, working reference | 70.74% |
| 0.9 | 69.14% |
| 1.1 | 76.48% |
| 0.5 (follow-up) | 56.59% |

The ten-observation estimate differs from the earlier 90-reference-snapshot
estimate (73.88%); these are different samples. Do not treat either as a
measurement of clipping over the new complete journeys.

The 0.9 trial reduces clipping slightly but drives worse. This does not prove
clipping is harmless or conv2 cannot be improved. It rejects these three global
scale changes on this working candidate without downstream retraining.
All evaluations use known scenarios, not unseen-map validation.

## Decision and checks

Keep **0.95 as the selected working reference**, **3.087070 / 17** as the
challenge-fitness winner and **3.159890 / 21** as the collection-count choice.
Do not promote any of these conv2 trials. The stronger 0.5 follow-up is recorded
below; no training or further search beyond these three trials has run.

- Unit scale preserves the working chromosome exactly.
- Bounds, exact chromosome round trips and parameter-by-name scope pass.
- Native forwards match the explicit calculations on ten fixed observations.
- Largest conv2 scaling discrepancy is below 0.0000064 (float32 rounding).
- All three saved/reloaded candidates drove all 30 cases with their own memory.
- All 90 route-derived scores and collection flags match the evaluator.
- The working file hash is unchanged; saved winner aliases exactly match the
  earlier champions. Source, candidate, score and library identities checked
  before reusing reference results; no old simulations repeated.

## Files

- Runner: `searches/predictive/test_conv2_scales.py`.
- Run: `results/predictive/conv2_scales_20261111_183444_494354Z/`.
- Trials: `conv2_0.9/candidate.npy` and `conv2_1.1/candidate.npy`.
- Each trial has `network.csv`, `network_routes.json` and per-case checkpoints.
- `scenario_comparison.csv` includes differences from both working and best-fitness references.
- `--resume FOLDER` continues the default test without repeating completed cases.
- [[conv2_scales_summary.json|Initial two-trial summary]] · [[conv2_scales_verification.json|Initial verification and gained/lost collections]].

## Stronger follow-up: factor 0.5

Halve only `conv2.weight` and `conv2.bias` on a fresh copy of the same working
rover. This is a total conv2 factor of 0.5, not half of the earlier 0.9 trial.
The earlier merged-Sigmoid 0.95 adjustment stays in place.

Fitness becomes **3.945864**, with **15/30 collections**, versus working
**3.099549 / 20**. Against the working rover, 9 individual
case scores improve and 21 worsen. This is worse overall.
Clipping on the same ten selected observations falls to **56.59%**, from 70.74%.
That is a substantial clipping reduction without a driving improvement. It
does not establish that conv2 cannot improve through other parameter changes
or retraining; this was a direct scaling test with other layers fixed.

Only 30 additional journeys were run. The earlier 0.9 and 1.1 scores were reused
for the combined plot. Native forwards, bounds, exact chromosome round trips
and the 2,064-parameter scope all pass. The factor-0.5 pre-activation scaling
matches exactly on the ten snapshots. All 30 route-derived scores and collection
flags match; maximum score discrepancy is about 0.0000011. The working baseline
and both saved winners remain unchanged.

- Follow-up run: `results/predictive/conv2_scales_20261111_184206_478759Z/`.
- Candidate: `conv2_0.5/candidate.npy`; combined reports and plot are in the same run.
- Command: `python "Morphing Rovers/searches/predictive/test_conv2_scales.py" --scales 0.5`.
- To resume this follow-up, retain `--scales 0.5` and add `--resume FOLDER`.
- [[conv2_aggressive_summary.json|Combined comparison, verification and gained/lost collections]].

![[conv2_scales.png]]
