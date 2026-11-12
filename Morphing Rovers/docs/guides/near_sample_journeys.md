# Teach final approaches on the lin4 rover's own states

Runner: `searches/predictive/train_near_sample_journeys.py`.

The Map 3, Scenario 5 diagnostic showed a recoverable near miss: the trained
lin4 rover stopped approaching at 8.37 units, while the collection radius is 6.
Teacher steering from its identical state collected five steps later. This
experiment asks whether additional examples can teach useful corrections without
damaging the rest of the behaviour.

## Collect recommendations, not teacher-driven paths

The collector is the fixed lin4 candidate at fitness 3.467306 / 15 collections.
It drives its own journeys with its own memory. At controller calls where the
sample is at most **44 map units** away, ask the same four-step teacher for a
recommended steering command. That distance is four maximum-length movements
(4 × 11); it is a chosen collection threshold, not a changed simulator rule.

A hook saves the values entering lin4, the fixed recurrent contribution from
the actual previous memory, the current features, and the teacher target. The
hook returns `None`, so advice does not replace the executed NN command. Verify
the observed journey exactly reproduces the saved collector route and score.

Use all 30 known cases, including successful and failed approaches. Cases that
never enter this distance contribute no new examples and need no new observed
simulation. Reuse already verified Map 3, Scenario 5 diagnostic labels instead
of asking the teacher again. Reconstruct the corresponding lin4 inputs and
check they reproduce that diagnostic's recorded commands and features.

Each case has a checkpoint so completed collection can be reused after an
interruption. Keep provenance for observed, reused and no-eligible-state cases.

## Two continuations isolate the data change

Both methods begin with independent copies of the same collector parameters,
a fresh Adam optimizer, learning rate 0.0001, and 100 additional updates:

| Method | Training objective |
|---|---|
| Old-only continuation | Scenario-balanced raw MSE on the original 11,229 observations |
| Near-sample mixture | 0.5 × old-example loss + 0.5 × new near-example loss |

Within each group, every represented scenario contributes equally, then the
steps within that scenario are averaged. Thus a long looping failure cannot
dominate simply by producing more near-sample examples. Cases with no new
examples remain represented by their old examples.

The control distinguishes the effect of adding examples from simply allowing
100 more optimizer updates. No learning-rate or architecture sweep is included.

## What is and is not trained

Both methods train only **1,681 parameters**: lin4's 1,600 weights and 40 biases,
plus 40 steering-output weights and one bias. Masks, activations, recurrent
weights, earlier layers and morph-output weights remain fixed. Check the final
morph-request signs on recorded observations, because those requests condition
teacher labels. New feature values can affect morph requests during fresh driving.

Training still uses fixed recorded memories, drawn from the original and current
collector journeys. It is not backpropagation through time. Aggregating new
states addresses example coverage; it does not eliminate all later distribution
changes or establish the cause of a previous failure.

## Evaluate the saved networks

Save and reload both candidates, then run all 30 complete NN journeys. Teacher
steering is not used in these evaluations. Compare with each other, the collector,
the 3.087070 / 17 incumbent and the 3.139301 / 19 alternative. Retain fitness and
collection winners separately. Known cases supply both labels and selection;
these scores are not unseen-map validation.

```powershell
.\.venv\Scripts\python.exe "Morphing Rovers/searches/predictive/train_near_sample_journeys.py"
```

Use `--collect-only` to stop after collection or `--resume FOLDER` to continue.
Inputs, versions, physics/teacher hashes and code settings must match. Training
is deterministically replayed and compared with any saved candidate; completed
journey evaluations are reused.

All artifacts stay in `results/predictive/near_sample_journeys_TIMESTAMP/`:
per-case examples/provenance, joined near examples, collection summary, method
training histories/candidates, full NN routes and scores, comparisons and winners.
