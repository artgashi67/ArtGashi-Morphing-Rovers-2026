---
type: experiment
tags: [rovers/experiment]
method: Train lin4 and steering row; frozen earlier weights and recorded source memories
kind: One-step hidden-layer imitation
scope: All 30 known challenge scenarios
platform: Local CPU
status: complete
outcome: Better copying fit but worse driving at 3.467306 / 15; retain 3.087070 / 17 and 3.139301 / 19
---

# 35 - Train lin4 and steering with recorded memories

[[00 - Start here|Project home]] · [[34 - Test directly fitted steering on full journeys]]

## Result

| Candidate | Full NN fitness ↓ | Samples |
|---|---|---|
| Starting NN | 3.087070 | 17/30 |
| Output only: 100 | 3.139301 | 19/30 |
| lin4 + steering: 100 | 3.467306 | 15/30 |

**Keep the existing checkpoints.** The lin4 trial is retained as experiment
evidence, not promoted. Its raw copying MSE is **0.471038** versus
**0.505604** for output-only training at the same 100-update budget. Its mean
teacher disagreement is **26.13 degrees**, versus 27.13.
This better fit did not improve complete journeys.

Against the starting NN, 20 case fitnesses improve
and 10 worsen. Collections gained on [(1, 2)]; lost on [(3, 1), (3, 5), (6, 2)].
Case pairs use one-based map and scenario numbers.

## What changed

- Train lin4's 1,600 weights and 40 biases, plus 40 steering weights and one bias:
  **1,681 trainable values**.
- Same 11,229 teacher observations, Adam learning rate 0.0001, 100 updates.
- Same equal total loss weight for each of the 30 scenarios.
- Preserve masks, activation codes, convolution/earlier dense parameters,
  recurrent weights and morph-output weights exactly.
- Start from the same 3.087070 / 17 checkpoint used for the output-only control.

## Why we needed different training inputs

The old saved features are produced after lin4, so treating them as fixed would
prevent lin4 from learning. Reconstruct each recorded terrain/state/memory input,
then capture the 40 values entering lin4 with a hook. Also cache the recurrent
contribution from the original recorded previous memory.

During training, recalculate:

```text
new_features = existing_activation5(trainable_lin4(saved_input) + fixed_recurrence)
raw_steering = trainable_output_weights dot new_features + trainable_bias
```

Backpropagation now reaches lin4 through the steering output and activation.
It stops at the fixed cached inputs. Source reconstruction agrees with the old
features within 0.000003308.

## Important limitation

Training uses the original rover's recorded previous memories. This is a
one-step training experiment, not backpropagation through a recurrent sequence.
On fresh journeys, the altered lin4 output becomes the next memory and affects
later commands. The training/evaluation memory difference is a plausible issue,
but this experiment does not establish it as the cause of the score change.

Morph-output weights remain fixed, but changing their feature inputs can change
their values. On all recorded observations the final trained morph-request sign
still matches the teacher-conditioning source request. New journeys can differ.

One failed 100-update setting does not prove lin4 training cannot help, and
lower training loss does not establish better driving. All labels and evaluation
use known challenge cases, not independent unseen-map validation. No other
training method was launched after this result.

## Files and checks

- Runner: `searches/predictive/train_lin4_steering.py`.
- Explanation: `docs/guides/lin4_steering_training.md`.
- Run: `results/predictive/lin4_steering_20261110_173335_030654Z/`.
- `lin4_examples.npz`: lin4 inputs, fixed recurrence, source features, targets, case IDs.
- `training_history.csv`, `fit.json`: one-step fitting measurements.
- `candidate.npy`: exported lin4 trial; saved and reloaded before driving.
- `network.csv`, `network_routes.json`: all 30 actual NN journeys.
- `best_candidate.npy`, `best_collection_candidate.npy`: retained prior winners.
- Exported metrics reproduce training metrics; exact chromosome round-trip and bounds pass.
- All other parameter tensors and the output mode row remain unchanged.
- All 30 scores and collection flags reconstruct from saved routes.
- [[lin4_steering_summary.json|Summary]] · [[lin4_steering_verification.json|Verification]] · [[lin4_input_verification.json|Input checks]].

![[lin4_steering.png]]
