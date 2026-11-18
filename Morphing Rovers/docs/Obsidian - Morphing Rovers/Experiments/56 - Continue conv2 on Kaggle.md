---
type: experiment
tags: [rovers/experiment]
method: Background continuation of saved conv2 and matched control
platform: Kaggle CPU
status: complete
outcome: 500 updates wins: Kaggle 2.301502 / 28; local 2.300927 / 28, independently repeated.
---

# 56 - Continue conv2 on Kaggle

[[00 - Start here|Project home]] · [[55 - Continue conv2 training with saved Adam state]]

## Starting point

The starting local saved-NN record was **2.307824 fitness / 27 collections**.
The Kaggle continuation is complete. Its 500-update winner is independently
verified locally on 17 November 2026.

Both the frozen-CNN control and conv2 model resume from their own **300-update
network and Adam states**. The original seeded batch schedule continues at 301.
Checkpoints are **500, 750 and 1,000 total updates**. Learning rate is unchanged
at 0.0001. The same examples, labels and 16-step windows are used.

The package is **141.4 MB**. It contains the maps,
recorded training data, both model/optimizer states, simulator and source code.
Terrain views are rebuilt from the preprocessed maps and recorded positions.
Complete hashes verify exact reconstruction of all **20,859**
original 89-by-89 views, so hundreds of megabytes need not be uploaded.

## Fair comparison in a different runtime

Fresh native evaluations of the original 27-collection reference and both
300-update starting models run first. Local scores are retained as history and
excluded from winner selection. Each new checkpoint drives all 30 native
scenarios. The selected fitness and collection winners receive independent
save/load repeats. At most **330 scenario journeys** run in total.

Every checkpoint is kept. The best candidate files update after each completed
evaluation. A rolling model/Adam state is also saved every 50 updates. Resume
requires the same package, runtime and settings. This is optimization on the
30 known scenarios, not a test on unseen terrain.

## Original run instructions

1. Upload `kaggle/packages/rover_conv2_300_to_1000.zip` as a Dataset named
   **rover-conv2-continuation** and attach it to a notebook.
2. Import `docs/kaggle/kaggle_conv2_continuation.ipynb`, or paste the companion
   `kaggle_conv2_continuation_cell.py` into one code cell.
3. Choose CPU / no accelerator, then **Save Version → Save & Run All**.
4. Download **conv2_300_to_1000.zip** from the completed notebook's outputs.

The launcher accepts either the uploaded ZIP or Kaggle's automatically extracted
folders. It writes scores, plots, candidates and all optimizer checkpoints to
`/kaggle/working/conv2_300_to_1000/` and creates a result ZIP.

## Local checks already completed

- All upload-manifest hashes and saved model/optimizer identities pass.
- All reconstructed terrain arrays match the original complete hashes.
- Both models perform two real optimizer updates from 300, retaining counters.
- An interrupted checkpoint is recovered exactly from the rolling Adam state.
- Notebook JSON and the pasteable launcher contain identical Python code.
- No full simulator journeys were rerun for package preparation.

[[conv2_kaggle_setup.json|Package verification]]

## Results — 17 November 2026

Kaggle: **Torch 2.11.0+cpu**, **NumPy 2.1.3**.
Local verification: **Torch 2.14.1+cpu**, **NumPy 2.5.4**.
Numbers are compared within their own environment.

| Total updates | Frozen CNN fitness ↓ | Collected | Learn conv2 fitness ↓ | Collected |
|---|---:|---:|---:|---:|
| 300 | 2.381049605 | 26/30 | 2.307541565 | 27/30 |
| 500 | 2.325891777 | 24/30 | 2.301502252 | 28/30 |
| 750 | 2.368869567 | 24/30 | 2.310146912 | 27/30 |
| 1000 | 2.354393657 | 24/30 | 2.340768468 | 25/30 |

The old 27-collection state/memory reference scores **2.330289662 / 27**
when freshly evaluated on Kaggle. The current 300-update conv2 reference is
**2.307541565 / 27** there; its known local score is 2.307823662 / 27.

**500 updates is the winner for both fitness and collection count.**
Same-runtime fitness gain over 300 updates: **0.262%**.
It recovers **Map 6, Scenario 5**, with no previously collected scenario lost.
The 750- and 1,000-update candidates regress, so the latest model is not selected.
This does not by itself establish overfitting or a general training limit.

## Local confirmation and selected rover

The exact Kaggle-trained chromosome is evaluated locally: **2.300927075 / 28**.
After saving and loading, all 30 routes and per-case scores reproduce exactly.
It collects the same 28 scenarios; only **Map 2 Scenario 1** and **Map 3 Scenario 3**
remain uncollected. It improves on the previous local record in fitness and
collection count. This remains an evaluation of the 30 known optimization cases.

New selected local candidate: `baselines/best_conv2_kaggle_2_300927.npy`.
Fingerprint: `2a6306b04805c389df627927c81494df638fa926bcec8a096400cd54b667f0f6`.
Adjacent JSON records local/Kaggle scores, file hash, provenance and confirmation.
Earlier protected candidates and the immutable working reference are unchanged.

All nine Kaggle candidates pass bounds, allowed-scope, exact chromosome roundtrip,
saved score/route and collection-flag checks. The uploaded runner is hashed as data,
not executed. All six new Adam checkpoints load with the expected update counters.
Both Kaggle best files match the selected candidate and the independent repeat.

Kaggle: **270 evaluation journeys**, **30 confirmation journeys**,
**5.38 minutes**. Additional local evaluation/confirmation: **60 journeys**.

Imported results: `results/kaggle/conv2_300_to_1000_20261117_151220_861789Z/`.
Review utility: `searches/diagnostics/inspect_conv2_kaggle_results.py ARCHIVE --output IMPORTED_FOLDER`.
`--local-check` evaluates and repeats the selected candidate locally; completed
same-environment routes are reused. Rechecking an import preserves verified local evidence.

[[conv2_kaggle_results.json|Independent verification and local evidence]]

![[conv2_kaggle_results.png]]
