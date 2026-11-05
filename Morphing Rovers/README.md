# Morphing Rovers

ESA's SpOC2 Morphing Rovers simulator and our learning experiments.

## Start here

Our current mask work is in **`searches/masks/`**. Predictive steering and imitation
training live together in **`searches/predictive/`**.

| Task | Open this file |
|---|---|
| Record terrain and compare masks | `searches/masks/inspect_teacher_masks.py` |
| Measure each mask's unique contribution | `searches/masks/inspect_mask_contribution.py` |
| Test the average-terrain mask | `searches/masks/test_mask2_average_terrain.py` |
| Test direct teacher steering | `searches/predictive/test_predictive_teacher.py` |
| Train on all scenarios | `searches/predictive/train_predictive_all_scenarios.py` |
| Train on the student's journeys | `searches/predictive/train_predictive_own_journeys.py` |
| Compare learning rates | `searches/predictive/compare_predictive_learning_rates.py` |

Run from VS Code, or from the `Projekti` terminal:

```powershell
.\.venv\Scripts\python.exe "Morphing Rovers/searches/masks/inspect_mask_contribution.py"
```

Scripts find their inputs through `searches/_paths.py`, independently of the
terminal's current folder.

## Folder guide

```text
Morphing Rovers/
  morphing_udp.py          ESA simulator and controller
  data/                    Maps and scenario coordinates
  baselines/               Fixed reference candidate
  searches/
    masks/                 Mask experiments and mask diagnostics
    predictive/            Teacher steering and imitation training
    output/                Earlier output-weight and steering searches
    hidden/                Earlier hidden-layer searches
    diagnostics/           General verification and trajectory checks
    examples/              Original example runner
    _paths.py              Shared input and result paths
  results/
    masks/                 Mask candidates, recordings, and reports
    predictive/            Local imitation-training runs
    teacher/               Direct-teacher routes and comparison plots
    output/                Earlier output-search candidates and scores
    hidden/                Earlier hidden-layer candidates
    kaggle/                Imported Kaggle runs, kept as downloaded
  docs/
    guides/                Experiment instructions and relocation table
    kaggle/                Notebooks and pasteable notebook cells
    reference/             Original challenge description
    exports/               Downloadable Obsidian vault ZIP
    Obsidian - Morphing Rovers/   Your existing vault
```

At the workspace level, `kaggle/packages/` contains upload ZIPs and
`kaggle/archive/` contains an old package-verification copy. `references/`
contains the external repository we examined.

## Current saved network

The best tested saved network is in:

```text
results/kaggle/learning_rate_comparison_20261104_185320_475817Z/best_candidate.npy
```

Its Kaggle fitness is **3.380890**, with **18/30 collections**. The matching
accumulated examples are `training_examples.npz` in that same run folder.
The older `results/output/best_candidate.npy` belongs to the earlier random
search; it is not the latest imitation-training winner.

Current mask evidence:

- `results/masks/teacher_masks_20261104_223151_305122Z/`: terrain patches, mask
  usage, contribution report, and weakest-patch picture.
- `results/masks/mask2_average_20261105_162813_934248Z/`: average-terrain trial,
  comparison picture, and paired journey results. The mask change was rejected.

## Kaggle and notes

- Open notebooks or copy cells from `docs/kaggle/`.
- Upload the appropriate ZIP from the workspace's `kaggle/packages/` folder.
- Existing upload ZIPs are self-contained snapshots with their original internal
  layout. Notebook launchers discover scripts by name and support either layout.
- A local reorganization does not update a dataset already attached to Kaggle.
- The Obsidian vault stays at its existing location. Start with `00 - Start here.md`.
- `docs/guides/file_moves.tsv` records every relocated file/folder.

Original challenge source: https://github.com/esa/SpOC2/tree/main/Morphing%20Rovers
