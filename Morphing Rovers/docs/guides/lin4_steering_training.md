# Train lin4 and steering together

Runner: `searches/predictive/train_lin4_steering.py`.

This tests one additional trainable layer, following the output-only controls.
Start from the same 3.087070 / 17-collection source network, with the same 11,229
four-step teacher observations, Adam learning rate 0.0001 and 100 updates.
Reuse the prior output-only 100-update result as a reference; do not repeat its
30 complete journey evaluations.

## What is trainable

| Parameters | Count |
|---|---:|
| `lin4.weight`, shape (40,40) | 1,600 |
| `lin4.bias`, shape (40,) | 40 |
| Steering output weights and bias | 41 |
| Total | 1,681 |

Masks, activation choices, convolution weights, earlier dense weights, recurrent
weights and the morph-output row remain fixed. Copy `lin4` and the steering
parameters into independent trainable objects. Adam receives only those objects.

## Why we need different cached inputs

Previously the saved features were the 40 values entering the output layer.
Those values are produced *after* lin4 and its activation. If we train lin4,
we must recalculate them as lin4 changes.

For each recorded situation, reconstruct the original terrain input from its
saved position, and load the recorded rover state and previous memory. A hook
on `lin4` captures the 40 values entering that layer. Cache those inputs and
the fixed recurrent contribution, `recurr(recorded_previous_memory)`.

Source forward calls must reproduce the saved source features within tolerance.
The reconstructed initial training calculation is checked too. These checks
guard against confusing values before and after lin4, or confusing old memory
with the current recurrent output.

## The trainable calculation

```text
new_features = existing_activation5(
    trainable_lin4(saved_lin4_input) + fixed_recurrent_contribution
)
raw_steering = trainable_steering_weights dot new_features + trainable_bias
loss = scenario-balanced mean((raw_steering - teacher_target)**2)
```

`loss.backward()` now sends gradients through the steering calculation, the
existing activation and lin4. It stops at the fixed cached inputs. Adam updates
the 1,681 selected values; bounds remain [-100,100].

This is **one-step training with recorded previous memories**, not training
through an entire recurrent sequence. The recorded memories remain source-NN
memories even after lin4 changes. On fresh journeys, new features become the
next memory and affect later commands. That is an important remaining limitation
and a reason to measure complete journeys after training.

The morph-output weights stay fixed, but changed features can change the
morph-output value. Verify its request sign still agrees with the source on
the recorded training observations, because the teacher labels were calculated
with those requests. Actual fresh journeys can still produce different requests.

## Export, evaluate and retain

Insert trained lin4 and steering values into a copy of the source rover.
Check all other parameters, masks and architecture codes remain identical.
Check chromosome bounds and exact round-trip. Save and reload the candidate,
then evaluate all 30 complete NN journeys without teacher steering overrides.

Keep fitness and collection winners separately, with the starting network and
previous 19-collection candidate eligible. These are known challenge scenarios
used for both fitting and selection, not independent unseen-map validation.

```powershell
.\.venv\Scripts\python.exe "Morphing Rovers/searches/predictive/train_lin4_steering.py"
```

Use `--check-only` to prepare/train without new journeys, or `--resume FOLDER`
to continue a run. Input preparation is cached, deterministic training is replayed
and checked against the saved candidate, and finished scenario evaluations are
reused. Changes to settings/source require a separate run.

Each run is kept together under `results/predictive/lin4_steering_TIMESTAMP/`:
settings, cached lin4 inputs, input checks, training history, exported candidate,
all 30 scores/routes, comparison files, and separately retained winners.
