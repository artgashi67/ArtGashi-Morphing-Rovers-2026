---
type: experiment
tags: [rovers/experiment]
method: Matched convolution learning and separate morph request gates
platform: Local CPU
status: complete
outcome: learn_conv2_100 establishes a verified fitness record of 2.314890 / 26. Keep 2.331062 / 27 as the collection choice; the three tested morph gates worsen missions.
---

# 54 - Learn convolution filters and test morph requests

[[00 - Start here|Project home]] · [[53 - Learn the terrain projection lin2]] · [[52 - Expand state and memory training on own journeys]]

## What we wanted to learn

The first convolution had not been trained. The second had only received global
scaling tests. The mode-output row stayed fixed during previous steering fits.
These are distinct questions, so we change them in separate experiments.
All start from the protected **2.331062 / 27-collection rover**.

## Morph requests: permission to switch, not a mask choice

`output[0] > 0` requests a morph. If cooldown is zero, the simulator chooses the
fastest of the four masks on the current patch. Requesting a switch does not
force a change if the current form is already best. Only an actual change
starts cooldown. This step's speed is computed using the old form before switching.

On the recorded source journeys there are **9667 calls**,
including **2053 with zero cooldown**. All raw requests
are positive. The stronger bound `bias - sum(abs(weights))` is
**5.783442 > 0**; with final Tanh features,
this output row remains positive for any legal hidden feature vector.

Three ordinary chromosome changes test never requesting, requesting above the
source eligible-call median, and above its 75th percentile. Thresholds stay fixed
throughout evaluation. Only morph-output row zero changes; steering weights,
masks and all other parameters are identical. Changed mode/state histories can
still alter later steering during the actual journey.

These are probes of existing mode-output confidence, not an optimized switching
teacher. Poor results do not prove that no selective morph policy could help.

## Convolutions: learn individual kernel values

The three arms share trainable `inp`, `lin3`, `lin4`, `recurr` and the steering
output row. The control freezes both convolutions. The other arms additionally
learn either `conv` or `conv2`; they never train both at once in this pilot.

| Arm | Trainable values |
|---|---:|
| Frozen CNN control | 5,321 |
| Learn first convolution | 6,297 |
| Learn second convolution | 7,385 |

The extra first-convolution values are 968 kernel weights and 8 biases.
The second adds 2,048 kernel weights and 16 biases. Kernel sizes, channels,
stride, activation functions and pooling remain unchanged. `lin2`, masks and
the morph-output row also stay frozen. This is learning filters, not multiplying
every filter by the same factor.

We reuse **11,192 original** and **9,667 own-journey** examples with the same
hybrid steering labels. Native replays verify every saved state, memory,
feature and route and cache the actual 89-by-89 landscapes. Large image arrays
are disk-backed and ignored by Git.

Each Adam update samples 8 sequences of 16 steps: 4 from each dataset, with
scenario and window sampled using seed 44. All three arms receive the exact
same schedule. Each window starts with the recorded source memory; the model
then generates its own memory for those 16 steps. This short-window training
differs from the previous full-case sequence fitting, so we fit a fresh control.
It does not differentiate through rover movement or the simulator.

Fresh Adam: learning rate **0.0001**, gradient norm limit **1**; checkpoints at
**25 and 100 updates**. Fitting uses raw steering MSE. Initial predictions
match exactly across arms; shared initial gradient error is
**0**. Both selected convolutions receive
finite, nonzero gradients. Exported/reloaded predictions match exactly, allowed
parameter scope and chromosome bounds pass, and every checkpoint drives all
30 complete native scenarios without teacher overrides.

## Actual results — 16 November 2026

| Method | Mean fitness, lower better | Collected | Recorded mode changes |
|---|---:|---:|---:|
| starting_27_collection | 2.331061836 | 27/30 | 962 |
| previous_strict_fitness | 2.330891530 | 25/30 | 956 |
| fixed_cnn_100 | 2.383388567 | 25/30 | 973 |
| fixed_cnn_25 | 2.586892426 | 22/30 | 992 |
| learn_conv1_100 | 2.367044608 | 25/30 | 983 |
| learn_conv1_25 | 2.643438558 | 20/30 | 994 |
| learn_conv2_100 | 2.314889959 | 26/30 | 959 |
| learn_conv2_25 | 2.576996553 | 22/30 | 978 |
| never_request | 2.761481019 | 21/30 | 0 |
| request_above_median | 2.802430332 | 18/30 | 252 |
| request_top_quarter | 2.913202234 | 18/30 | 109 |

Mode changes count adjacent differences in recorded modes over all 30 routes;
they are not request counts and exclude an initial-mode change not represented
as an adjacent pair in the record.

## Decision and limits

**learn_conv2_100 establishes a verified fitness record of 2.314890 / 26. Keep 2.331062 / 27 as the collection choice; the three tested morph gates worsen missions.**

Selected fitness: **2.314889959 / 26**.
Selected collection choice: **2.331061836 / 27**.

This is one short convolution-learning budget and three simple morph gates.
It does not exhaust these layers or establish performance on unseen terrain.
Training loss and complete-journey scores answer different questions.

New evaluation journeys: **270**.
Independent new-record confirmation journeys: **30**.
Runtime: **6.44 minutes locally**. Kaggle was not needed.
All original protected candidates and the immutable working reference are preserved.

Runner: `searches/predictive/compare_convolutions_and_morph_requests.py`.
Run: `results/predictive/cnn_morph_20261116_172446_297699Z/`.
`--phase morph`, `--phase cnn`, or default `all` choose the experiment.
`--resume FOLDER` checks source, code and data identities, replays fitting
deterministically and reuses completed native evaluations.

[[cnn_morph_summary.json|Full results]] · [[cnn_morph_report.json|Independent verification]] · [[cnn_morph_setup.json|Gradient checks]] · [[morph_requests_diagnostic.json|Request thresholds]]

![[cnn_morph_comparison.png]]
