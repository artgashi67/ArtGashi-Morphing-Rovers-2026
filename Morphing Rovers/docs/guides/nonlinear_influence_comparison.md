# Example importance versus a different activation

Runner: `searches/predictive/compare_nonlinear_influence.py`.

These are two separate experiments from the same fixed 3.087070 / 17-collection
network and the same 11,229 four-step teacher-labelled observations. Neither
experiment combines both changes. All masks and earlier weights stay fixed.

| Method | Example importance | Final hidden activation | Output training |
|---|---|---|---|
| Ordinary control, reused | Equal within each scenario | Tanh | 100 updates |
| Weighted examples | Nonlinear source disagreement | Tanh | 100 updates |
| Activation alternative | Equal within each scenario | Softsign | 100 updates |

All three train only the 40 steering weights and one steering bias, with Adam
learning rate 0.0001. The activation alternative additionally changes the final
activation code from 2 to 4. This is an existing challenge gene, so its exported
candidate works in the original simulator. It also changes the recurrent state
passed to the next step; it is not a transformation of raw terrain or state inputs.

## Weighted examples

For each recorded observation:

```text
d = abs(starting clipped steering - teacher steering) / 2
importance = 0.1 + 0.9 * d**2
```

Commands lie in [-1,1], so d lies in [0,1] and importance in [0.1,1]. This is a
bounded measure of disagreement, not proof that a terrain patch is difficult.
Importance is calculated once before training and stays fixed. It is separate
from the neural-network weights Adam learns.

Normalize importance within each scenario so every scenario still contributes
1/30 of the total loss. Thus this test changes which steps receive attention
within a case, while preserving the equal influence of the 30 cases. Report
ordinary scenario-balanced MSE alongside the weighted training objective;
their values answer different questions.

## Activation alternative

The source candidate already uses Tanh immediately before its final output:

```text
Tanh(z) = tanh(z)
Softsign(z) = z / (1 + abs(z))
```

Both keep the sign and compress values toward [-1,1], but compress them
differently. Recalculate the alternative's 40 features from the saved terrain,
state and source input memory. Do not reuse the original feature vectors as if
the activation were unchanged, or invert nearly saturated activation values.

The saved memories come from the starting network's journeys. This is a
one-step imitation dataset on those states, not a rollout of the new network.
At 90 sampled observations, reconstruct the original input and verify that the
source forward call reproduces its saved features. Also check that the new
activation preserves the original morph-request sign at every recorded state,
because those requests were used when the teacher produced its targets. If
requests differ, stop rather than silently reusing incompatible teacher labels.

## Full journeys decide

First replay ordinary training and require exact agreement with the previous
100-update candidate. Check source hashes and library versions before reusing
its 30 measured scores. Evaluate only the two new candidates on all 30 complete
NN journeys. No teacher overrides steer these evaluation journeys.

Fresh journeys use each network's own newly calculated recurrent memory and
inputs. Morph requests can also differ on these new states despite the fixed
morph-output weights. Compare fitness and sample collections, preserving the
unchanged network as an eligible winner. Training and selection both use known
challenge cases; this is not unseen-map validation or a general comparison of
all possible weighting functions and activations.

## Run and files

```powershell
.\.venv\Scripts\python.exe "Morphing Rovers/searches/predictive/compare_nonlinear_influence.py" --check-only
```

This prints its new run folder. Continue that folder with:

```powershell
.\.venv\Scripts\python.exe "Morphing Rovers/searches/predictive/compare_nonlinear_influence.py" --resume "PATH_TO_RUN"
```

Omit `--check-only` to train and evaluate in one invocation. The runner keeps
completed scenario evaluations on resume. A completed comparison includes:

- `settings.json`: source and dataset fingerprints, versions and test settings.
- `example_weights.npz`: difficulty, importance and normalized loss weights.
- One folder per method: candidate and training history; new methods also have
  `network.csv`, `network_routes.json` and a per-scenario resume checkpoint.
- `comparison.csv`, `scenario_comparison.csv`, `summary.json` and `verification.json`.
- `best_candidate.npy` and `best_collection_candidate.npy`: separate choices.

Original reference results are left in their existing folder.

## Completed local result (2026-11-10)

Fitness choice: Starting NN at 3.087070 / 17 samples. Collection choice: Ordinary training at 3.139301 / 19 samples.

| Method | Fitness | Samples | Evaluation |
|---|---|---|---|
| Starting NN | 3.087070 | 17/30 | Reused after exact replay check |
| Ordinary training | 3.139301 | 19/30 | Reused after exact replay check |
| Weighted examples | 3.368918 | 17/30 | New full evaluation |
| Softsign activation | 8.672416 | 0/30 | New full evaluation |
