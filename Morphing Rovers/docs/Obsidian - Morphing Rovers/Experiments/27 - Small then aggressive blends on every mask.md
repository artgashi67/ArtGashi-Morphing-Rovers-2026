---
type: experiment
tags: [rovers/experiment]
method: Individual mask blends in two phases with checkpoint reuse
kind: Four-mask teacher comparison
scope: All 30 scenarios per candidate
platform: Local checkpoints and Kaggle CPU continuation
status: complete
outcome: Baseline wins fitness; 2% mask 3 reaches 29 samples
---

# 27 - Small then aggressive blends on every mask

[[00 - Start here|Project home]] · [[Experiment register.base|Experiment table]]

## Plan

Use the original four-step teacher candidate and the same step-34 patch as
notes 24–26. Change one mask at a time. Each proposal starts fresh; the other
three masks and every neural parameter remain original.

1. Small phase: 2%, 5%, 10% blends on masks 0, 1, 2, and 3.
2. Aggressive phase: 25%, 50%, 100% blends on each mask.

There are 24 combinations. Seven full sweeps already existed: mask 2 at 10%,
and masks 2 and 3 at 25%, 50%, and 100%. Patch-screen scores alone are not full
mission results: mask 2 at 2% and 5% still needs full evaluation.

## Local progress before switching to Kaggle

The user chose a Kaggle background run, so the local batch was stopped.
Four more full sweeps finished locally. All collected 28/30 and were worse
than the unchanged local teacher baseline, **1.738585691**.

| Mask ID | Blend | Full teacher fitness, lower is better |
|---|---|---|
| 0 | 2% | 1.804165165 |
| 0 | 5% | 1.815649748 |
| 0 | 10% | 1.847452005 |
| 1 | 2% | 1.791526302 |

Mask 1 at 5% has three completed scenarios saved. These are not a full score.
The package preserves **11 full sweeps plus these three scenarios**.
There are **13 unfinished sweeps / 387 remaining scenario simulations**.

## Kaggle background run

- Dataset name: `rover-all-mask-blends`.
- Upload: workspace `kaggle/packages/rover_all_mask_blends.zip`.
- Notebook: `docs/kaggle/kaggle_all_mask_blends.ipynb`.
- Pasteable alternative: `docs/kaggle/kaggle_all_mask_blends_cell.py`.
- Select CPU, attach the dataset, then **Save Version → Save & Run All**.
- Download `all_mask_blends_results.zip` from the completed notebook's Output.

The launcher handles both an automatically unpacked dataset and an intact ZIP.
It copies the project to writable `/kaggle/working`, verifies file hashes, and
checkpoints each completed scenario. Running the cell again in the same session
continues without repeating completed simulations. A new saved notebook version
starts a new session; continuation then requires restoring that run's outputs.

## Fair comparisons across environments

Historical local sweeps used Torch 2.14.1+cpu / NumPy 2.5.4. The earlier Kaggle
four-step baseline used Torch 2.11.0+cpu / NumPy 2.1.3. Both baseline tables are
included. The runner selects a matching-version baseline; new library versions
require a new baseline control (30 additional scenarios).

Completed historical sweeps are retained without repeating their cases. They
are labelled `historical_other_versions` when their versions differ. The
partially completed sweep is labelled `mixed_versions_checkpoint` if resumed
in another environment. Such scores remain useful historical evidence, but
are excluded from selecting the current-environment winner. Matching library
versions also do not guarantee bit-identical results on different hardware.

The heatmap marks these entries **H**. **R** marks reused comparable results.
Read the source labels in `trials.csv` before comparing close scores.

## Files

- Runner: `searches/masks/compare_all_mask_blends.py`.
- Original local progress: `results/masks/all_mask_blends_20261106_124642_813430Z/`.
- Kaggle results: `/kaggle/working/all_mask_blends_results/`.
- `summary.json`: completion, baseline, eligible winner, provenance labels.
- `trials.csv`: all 24 results and eligibility for winner selection.
- `small/`, `aggressive/`: candidate, per-scenario checkpoint, scores, routes.
- `all_mask_blends.png`: final four-mask/six-amount score matrix.
- `best_teacher_candidate.npy`: baseline or the best eligible proposal.

Package verification checked hashes, syntax, isolated imports, both dataset
formats, and simulated checkpoint reuse. It ran **no additional rover journeys**.

## Results

The Kaggle continuation completed successfully. All **24 combinations / 720
stored case results** are accounted for. The new Kaggle work completed the
remaining 387 scenario simulations in approximately **31.74 minutes**.

- 12 entirely Kaggle sweeps are comparable with the Kaggle baseline.
- 11 completed local sweeps are historical results from other library versions.
- 1 sweep preserves three local cases and adds 27 Kaggle cases; its combined
  score is labelled mixed-environment and excluded from winner selection.

No comparable proposal improves mean fitness. The saved winner is exactly the
unchanged original teacher candidate.

| Teacher design | Fitness, lower is better | Samples |
|---|---|---|
| Original masks | **1.738586** | 28/30 |
| Mask 3, 2% blend toward the fixed patch | 1.761067 | **29/30** |

The mask-3 alternative has 1.29% worse mean fitness but collects the sample in
**Map 2, Scenario 1**, which the baseline misses. It collects on movement step
496, close to the 500-step limit. **Map 3, Scenario 3** remains unsuccessful.
Across cases it improves 12 scores, worsens 14, and leaves four unchanged.
Keep this as a higher-collection teacher alternative, not the fitness winner.

Mask 1 at 5% also reports 29 samples and fitness 1.755423, but its aggregate
mixes the three local prefix cases with 27 Kaggle cases. It is retained as
historical evidence and is not promoted as a same-environment winner.

### All combinations

Each cell is `fitness / samples source`. **N** = new Kaggle, **H** = historical
local, **M** = mixed checkpoint. Only N entries participate in Kaggle selection.

| Mask ID | 2% | 5% | 10% | 25% | 50% | 100% |
|---|---|---|---|---|---|---|
| 0 | 1.804165 / 28 H | 1.815650 / 28 H | 1.847452 / 28 H | 1.855280 / 28 N | 1.839083 / 28 N | 1.889228 / 28 N |
| 1 | 1.791526 / 28 H | 1.755423 / 29 M | 1.785540 / 28 N | 1.810512 / 28 N | 1.812579 / 28 N | 1.810390 / 28 N |
| 2 | 1.793505 / 28 N | 1.790942 / 28 N | 1.801788 / 28 H | 1.792810 / 28 H | 1.785671 / 28 H | 1.793447 / 28 H |
| 3 | 1.761067 / 29 N | 1.785257 / 28 N | 1.790995 / 28 N | 1.799033 / 28 H | 1.800673 / 28 H | 1.836851 / 28 H |

### Saved results and checks

- Imported run: `results/kaggle/all_mask_blends_20261106_b3a0bb7d/`.
- `review.json`: import checksum, provenance and independent score checks.
- `paired_scenarios.csv`: every proposal versus the Kaggle baseline.
- `best_teacher_candidate.npy`: unchanged original teacher.
- `alternatives/teacher_29_samples_mask3_blend02.npy`: preserved 29-sample form,
  with a JSON sidecar recording its policy, versions, score, and tradeoff.
- [[all_mask_blends_summary.json|Original Kaggle summary]] · [[all_mask_blends_review.json|Validation and comparison]].

All 24 candidates match the requested blend, unchanged neural parameters, and
challenge bounds. All 720 stored scores and collection flags reconstruct from
their saved routes; maximum fitness difference is below 0.000000248. Baseline
versions match the included Kaggle reference. No new simulations were run to
review this archive.

![[all_mask_blends_results.png]]

### Interpretation alongside the newer cell search

This batch tests blends toward **one particular terrain patch**. It does not
establish that masks cannot improve through other changes. The newer individual
cell search in [[29 - Protect coverage while changing individual mask cells]]
already improved the actual saved neural-controller fitness to **3.087070**,
with **17/30 samples**, versus the earlier 3.350656 / 19-sample checkpoint.

These Kaggle results use the four-step teacher override and do **not** evaluate
that neural controller. Keep the established teacher fitness winner and both
neural-controller checkpoints. The 29-sample teacher is a separate tradeoff to
investigate, with no claim of improvement on unseen terrain.

### Earlier launch issue

The first attempt stopped with `KeyError: 'x'`: JSON loading had replaced the
recorder's default-list dictionaries with ordinary dictionaries. The corrected
loader merges saved routes into a fresh `Record`, preserving completed cases.
The repaired continuation is the completed archive reviewed here.

[[25 - Aggressive mask 2 blends]] · [[26 - Improve the active mask 3]]
