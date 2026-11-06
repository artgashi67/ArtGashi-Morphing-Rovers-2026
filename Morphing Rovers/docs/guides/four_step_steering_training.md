# Training steering from the four-step teacher

Runner: `searches/predictive/train_four_step_steering.py`.

The lost-sample diagnostic showed that teacher steering can recover Map 1,
Scenario 2 with the current masks, even after takeover at step 400. This
experiment asks whether the saved NN can learn useful parts of that behaviour.

## 1. Collect examples while the NN drives

Start from the fixed 3.087070 / 17-collection checkpoint. For every controller
call, observe its state and ask the four-step teacher for a normalized turn.
The observer returns `None`; the NN continues executing its own commands.
Every newly observed route must exactly match the saved source NN route.

Reuse the verified 500 examples from Map 1, Scenario 2. Collect the other 29
scenarios once, saving each case separately for continuation after interruption.
Earlier direct-teacher labels are not mixed in because they describe a different
steering policy. The teacher itself does not update weights or provide gradients.

One example contains 40 features and a scalar teacher target. The features are
the controller's current recurrent output, fed to the final linear layer.
The input memory is also 40 values, but it is the previous recurrent state and
is stored separately. Applying the unchanged output layer to the saved features
must reproduce the NN's recorded steering command within float tolerance.

## 2. Allow only 41 numbers to change

The trainable prediction is:

```text
raw steering = weight[0] × feature[0] + ... + weight[39] × feature[39] + bias
```

Copy the starting steering row into one trainable 40-value vector and one
trainable scalar bias. Adam receives only those two parameters. All masks,
the other output row, the earlier layers, recurrence, and architecture codes
remain fixed. The exported candidate is checked against that scope explicitly.

`loss.backward()` differentiates this linear prediction with respect to those
41 numbers. It does not backpropagate through the simulation, teacher, or earlier
feature-producing network. `optimizer.step()` then updates the vector and bias.

The loss uses raw predictions against teacher commands. Actual steering is
still clamped to [-1,1] by the controller when driving. We report the clipped
command error as well as the raw training loss.

## 3. Give each scenario equal weight

An unsuccessful journey can produce 500 examples while a shorter successful
journey produces fewer. A plain average over all rows would give longer cases
more influence. Instead use:

```text
loss = average over 30 scenarios(
    mean squared steering error within that scenario
)
```

These are all known challenge scenarios. The fit metrics describe the training
examples; they are not unseen-map validation. Better copying alone does not
establish better closed-loop driving.

## 4. Export and test two checkpoints

Use learning rate 0.0001 and one sequence of 100 full-batch updates. Save the
25-update and 100-update checkpoints. Export each as a complete 19,133-value
candidate and evaluate the saved file on all 30 fresh NN journeys, without
teacher overrides. Compare fitness and collection count with the unchanged
source checkpoint. Keep the source as an eligible winner.

Earlier layers are frozen, so the recorded feature vectors remain valid for
the fixed examples. Once steering changes, however, the rover can reach new
positions and recurrent states. That is why complete journey evaluation is
essential even if MSE decreases. NN morph commands may also change on those new
inputs, although their parameters were not trained.

## Files and commands

Run the full experiment locally on CPU:

```powershell
.\.venv\Scripts\python.exe "Morphing Rovers/searches/predictive/train_four_step_steering.py"
```

Collect only:

```powershell
.\.venv\Scripts\python.exe "Morphing Rovers/searches/predictive/train_four_step_steering.py" --collect-only
```

Continue a partially completed run using its original settings:

```powershell
.\.venv\Scripts\python.exe "Morphing Rovers/searches/predictive/train_four_step_steering.py" --resume "PATH_TO_RUN"
```

Completed collection cases and evaluation scenarios are reused. The short,
deterministic training sequence is replayed from the fixed starting row on
resume; any existing exported checkpoint must match exactly. Changing training
settings requires a separate controlled run.

Each `results/predictive/four_step_steering_TIMESTAMP/` folder contains:

- `settings.json` and `starting_candidate.npy`: fixed inputs and source hashes.
- `cases/`: individual observed examples, measurements, and provenance.
- `training_examples.npz`: joined features, targets, NN commands and case IDs.
- `training_history.csv`: recorded fitting errors.
- `epoch_025/`, `epoch_100/`: exported trials, fit metrics, NN routes and scores.
- `scenario_comparison.csv`: baseline versus each trial on all 30 cases.
- `best_candidate.npy`: lowest full-fitness candidate among baseline and trials.
- `best_collection_candidate.npy`: most collections, with lower fitness breaking ties.
- `summary.json`: actual journey results, collection counts, and decision.
