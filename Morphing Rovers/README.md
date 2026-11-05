# Morphing Rovers

ESA's SpOC2 Morphing Rovers simulator and our learning experiments.

## Start here

Our current mask work is in **`searches/masks/`**. Predictive steering and imitation
training live together in **`searches/predictive/`**.

| Task | Open this file |
|---|---|
| Compare four-step and larger-view teachers | `searches/diagnostics/compare_waypoint_teachers.py` |
| Compare mask changes and terrain-aware routes | `searches/diagnostics/compare_masks_and_routes.py` |
| Record terrain and compare masks | `searches/masks/inspect_teacher_masks.py` (use `--teacher lookahead` for current routes) |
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
results/masks/mask2_lookahead_updates_20261105_171752_582126Z/best_network_candidate.npy
```

Its local fitness is **3.350656**, with **19/30 collections**.
This changes only mask 2 from the earlier 3.380890 checkpoint; network weights
stay unchanged. The original is reevaluated locally in the same run for comparison.
No new training-example dataset was collected for this mask change. Earlier
accumulated examples remain in
`results/kaggle/learning_rate_comparison_20261104_185320_475817Z/training_examples.npz`.

The lookahead teacher separately retains the original masks at fitness 1.738586.
Its retained input candidate is `best_teacher_candidate.npy` in the new run.
That teacher score is not an exported-network result. Fixed-reference experiments
retain their explicit original checkpoint defaults for reproducibility.

The larger-view waypoint teacher was tested on all 30 cases on Kaggle and
rejected: fitness **2.111872 vs 1.738586** for four-step lookahead, both with
28 collections. It improved one scenario and worsened 29. Evidence and plots
are in `results/kaggle/waypoint_comparison_20261105_174918_833383Z/`; see
`docs/guides/waypoint_teacher.md`. No network was trained in that comparison.

Current mask evidence:

- `results/masks/lookahead_masks_20261105_170833_781606Z/`: current lookahead-route
  terrain, mask contributions, and slow/aligned-section diagnostics.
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
