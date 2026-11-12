---
type: experiment
tags: [rovers/experiment]
method: Explicit/native forward comparison on five selected pairs plus 90 reference snapshots
kind: Offline layer trace; no training
scope: 100 saved source-network observations
platform: Local CPU
status: complete
outcome: Conv2 Hardtanh clips 73.88 percent of reference outputs; merged Sigmoid has 60.69 percent low-slope units; causal driving bottleneck not proven
---

# 39 - Trace similar features through the controller

[[00 - Start here|Project home]] · [[38 - Check distance scale and conflicting feature neighbours]]

## What we checked

Trace five close-feature pairs whose teacher commands differ by at least 45
degrees. Select the first five eligible pairs from the earlier sorted list,
without reusing an observation. Also trace the first, middle and last saved
observation of each of 30 scenarios: 90 reference snapshots for context.

Reconstruct the saved terrain, state and previous memory. Retain the values
before and after each operation, and verify this explicit calculation exactly
matches native `Controller.forward`, saved features and recorded steering.
All 100 traced observations pass with zero reconstruction error. No simulator
journeys, teacher-label collection, fitting or candidate changes were performed.

## Results

Low slope means at most **5% of that activation's maximum derivative**. For
Hardtanh this counts fully clipped values; for smooth activations it counts
values in nearly flat regions. Reference percentages give equal weight to each
of the 90 selected snapshots, not all steps in the complete dataset.

| Activation | Reference low-slope units | Median normalized difference retention in five pairs |
|---|---|---|
| conv1_hardsigmoid | 0.28% | 1.000 |
| state_tanh | 4.14% | 0.631 |
| conv2_hardtanh | 73.88% | 0.374 |
| merged_sigmoid | 60.69% | 0.223 |
| final_tanh | 19.97% | 0.293 |

Two places stand out in this trace:

1. **Second convolution → Hardtanh:** about 73.88% of reference outputs are
   clipped to -1 or +1. Differences between values on the same clipped side
   disappear at those coordinates. Other coordinates can still retain information.
2. **Terrain/state sum → Sigmoid:** about 60.69% of reference units are nearly
   flat. The combined values still differ before Sigmoid; the activation strongly
   reduces those differences in the selected examples.

The first Hard sigmoid is almost entirely in its linear region. Its raw
differences shrink by approximately 1/6, its ordinary maximum slope, rather
than being erased by clipping. State-path Tanh has only about 4.14% low-slope
units in the reference snapshots. Final Tanh has about 19.97%.

## Follow the example pair

Map 4 Scenario 3 step 226 versus Map 5 Scenario 3 step 179:

- Teacher requests **+22.5 degrees** and **-45 degrees**.
- The source network requests roughly **-1.33 degrees** and **-3.32 degrees**.
- Terrain `lin2` contribution difference RMS: 0.57745.
- State `lin3` contribution difference RMS: 0.30418.
- Combined sum difference RMS: **0.67926**.
- After merged Sigmoid: **0.02579**.
- After lin4, recurrence and final Tanh: feature difference RMS **0.01115**.

The terrain/state sum does not cancel the differences away in this pair; its
delta alignment cosine is positive (about 0.10). There is some cancellation
when the lin4 and memory contributions combine, but the merged Sigmoid is an
earlier clear contraction point. These are descriptive observations, not proof
that those discarded differences are the ones required for good steering.

## Why the retention measure is normalized

Raw RMS values across different layers are not directly comparable measures of
information. Layer widths, scaling and biases differ. For each activation we
compare matching pre/post coordinates, then divide the difference ratio by
that activation's maximum slope. A normalized value near 1 means the difference
has undergone ordinary maximum-slope scaling; smaller values show extra
contraction. The plot also gives the low-slope fraction for ordinary snapshots.

## What this does and does not establish

This identifies existing saturation, including on ordinary snapshots, and
shows how five selected pairs become closer inside the current network. The
pairs were deliberately selected for close final features, so their contraction
is not an unbiased estimate of all observations. The reference snapshots also
show that saturation is a general property, not unique to these pairs.

Saturation is not automatically harmful. Remaining coordinates may preserve
useful distinctions; teacher recommendations may be discontinuous or nonunique.
This diagnostic cannot establish that removing saturation improves journey
fitness, that information is completely missing, or which parameter change wins.

A focused next experiment could mildly rescale the values entering the merged
Sigmoid using its existing input weights/bias, keeping the activation code and
masks fixed. That would target the measured location rather than changing the
last Tanh again. It would still require actual NN journey evaluation, and a
global scale change could disturb behaviour. No rescaling or training was done.

## Files

- Runner: `searches/diagnostics/trace_feature_pairs.py`.
- Run: `results/predictive/feature_pair_trace_20261111_171928_491470Z/`.
- `stage_distances.csv`: raw and scale-relative differences at each operation.
- `activation_comparisons.csv`: per-pair pre/post differences and clipping effects.
- `reference_activation_stats.csv`: descriptive saturation on 90 snapshots.
- `pair_1_stages.npz` through `pair_5_stages.npz`: saved intermediate arrays.
- Explicit forward, saved features and steering all match exactly; parameters
  and architecture remain unchanged. Saved pair distances independently recheck.
- [[feature_pair_trace_summary.json|Full trace summary and numerical checks]].

![[feature_pair_trace.png]]
