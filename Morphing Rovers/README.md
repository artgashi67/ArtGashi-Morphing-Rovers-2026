# Morphing Rovers

ESA's SpOC2 Morphing Rovers simulator and our learning experiments.

## Start here

Our current mask work is in **`searches/masks/`**. Predictive steering and imitation
training live together in **`searches/predictive/`**.

| Task | Open this file |
|---|---|
| Train the current steering row from four-step teacher labels on NN journeys | `searches/predictive/train_four_step_steering.py` (25/100 updates; masks fixed) |
| Diagnose a lost NN collection and check teacher takeover from identical states | `searches/diagnostics/diagnose_lost_sample.py` (default Map 1, Scenario 2; no training) |
| Search small individual mask-cell changes with coverage protection | `searches/masks/search_mask_coverage.py` (`--screen-only`; then `--resume FOLDER --evaluate-top 2`) |
| Explain where a saved mask trial changes movement and teacher decisions | `searches/diagnostics/diagnose_mask_route_changes.py` (offline; no new journeys) |
| Small changes on all masks, then aggressive changes, reusing finished tests | `searches/masks/compare_all_mask_blends.py` (`--plan-only` previews; `--resume FOLDER` continues) |
| Compare 25%, 50%, and 100% blends by full teacher fitness | `searches/masks/test_map4_aggressive_blends.py` (default mask 2; `--mask-index 3` for mask 3) |
| Test a small mask-2 change using difficult Map 4 patches | `searches/masks/test_map4_specialist_mask.py` |
| Explain slow movement on Map 4, Scenario 2 | `searches/diagnostics/inspect_scenario_modes.py` |
| Compare headings at the recorded slow positions | `searches/diagnostics/inspect_scenario_headings.py` |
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

The best tested saved candidate by challenge fitness is:

```text
results/masks/mask_coverage_20261106_133215_245804Z/best_network_candidate.npy
```

Local fitness is **3.087070**, with **17/30 collections**. That file remains
the lowest-fitness saved NN. Only mask-2 cell values differ from its source;
it was freshly reevaluated after saving.

A newer **19/30-collection alternative** has fitness **3.139301**:

```text
results/predictive/four_step_steering_20261106_144038_138607Z/best_collection_candidate.npy
```

Four-step teacher imitation changes only 40 steering weights and one bias.
Its all-30-case evaluation recovers Map 1, Scenario 2. This is 6.31% lower
fitness than the previous 19-collection checkpoint at **3.350656**, which remains
in `results/masks/mask2_lookahead_updates_20261105_171752_582126Z/best_network_candidate.npy`.
Keep the fitness winner and higher-collection alternative separately.

Method: `docs/guides/mask_coverage_search.md`; Obsidian experiment 29.
The lookahead teacher separately retains original masks at **1.738586 / 28**.
Its candidate remains in the earlier mask2_lookahead_updates run. Neither new
cell proposal improved its teacher fitness. Teacher scores require the steering
override and are separate from actual saved-controller results.

Four-step teacher training uses 11,229 newly labelled NN states in `results/predictive/four_step_steering_20261106_144038_138607Z/training_examples.npz`. Earlier direct-teacher training data remain
in `results/kaggle/learning_rate_comparison_20261104_185320_475817Z/training_examples.npz`.
Existing fixed-reference experiments retain their original defaults.

The larger-view waypoint teacher was tested on all 30 cases on Kaggle and
rejected: fitness **2.111872 vs 1.738586** for four-step lookahead, both with
28 collections. It improved one scenario and worsened 29. Evidence and plots
are in `results/kaggle/waypoint_comparison_20261105_174918_833383Z/`; see
`docs/guides/waypoint_teacher.md`. No network was trained in that comparison.

Latest imitation test: `results/predictive/four_step_steering_20261106_144038_138607Z/`.
Neither trained checkpoint beats the starting NN's full fitness of 3.087070. Keep its 17-collection checkpoint. Separately preserve update 100: **3.139301 / 19 collections**. It recovers Map 1, Scenario 2 and improves on the earlier 3.350656 / 19-collection NN by 6.31% in fitness. This is a useful higher-collection alternative, while 3.087070 remains the fitness winner. The method uses four-step labels on the starting NN's own journeys,
with masks fixed and only 41 output parameters trainable. See Obsidian experiment
31 and `docs/guides/four_step_steering_training.md`.

Current steering diagnostic: `results/teacher/lost_sample_20261106_142213_453099Z/`.
On Map 1, Scenario 2 the current NN misses at 500 steps, about 60 units away.
The teacher with the same candidate collects at 301 steps; takeover at step 400
collects at 445. Prefix state and recurrent memory match exactly. No training or
exported-controller update was performed; see Obsidian experiment 30.

Current mask evidence:

- `results/kaggle/all_mask_blends_20261106_b3a0bb7d/`: completed 24-combination blend study;
  12 fresh Kaggle sweeps, 11 historical local sweeps, and one mixed checkpoint.
  The original teacher wins mean fitness at 1.738586 / 28 samples. Mask 3 at 2%
  reaches 29 samples at 1.761067; it fixes Map 2, Scenario 1 and is retained in
  `alternatives/teacher_29_samples_mask3_blend02.npy`. This requires the teacher
  steering override and is not a saved-neural-controller score. All 720 stored
  case scores and candidate fingerprints passed import validation.

- `results/masks/map4_aggressive_mask3_20261106_115147_211420Z/`: same blends
  applied to the form active at the original source step, with mask 2 original.
  Local source-patch speed improves strongly; full teacher fitness worsens for
  all three proposals. The original teacher masks remain retained.
- `results/masks/map4_aggressive_20261106_111947_179401Z/`: 25%, 50%, and 100%
  blends toward the same step-34 patch, each driven on all 30 teacher cases.
  All are worse than the original teacher masks; the actual network was not evaluated.
- `results/masks/map4_specialist_20261106_110645_494212Z/`: 12 small mask-2
  proposals screened on difficult Map 4 terrain. The selected proposal improved
  recorded matching but worsened full teacher and network fitness; it was rejected.
- `results/masks/lookahead_masks_20261105_170833_781606Z/`: current lookahead-route
  terrain, mask contributions, and slow/aligned-section diagnostics.
- `results/masks/teacher_masks_20261104_223151_305122Z/`: terrain patches, mask
  usage, contribution report, and weakest-patch picture.
- `results/masks/mask2_average_20261105_162813_934248Z/`: average-terrain trial,
  comparison picture, and paired journey results. The mask change was rejected.

## Kaggle and notes

Current mask continuation: `docs/kaggle/kaggle_all_mask_blends.ipynb`, with
workspace `kaggle/packages/rover_all_mask_blends.zip` uploaded as dataset
`rover-all-mask-blends`. It tests small changes on every mask before aggressive
changes, preserving 11 completed sweeps and three partial scenarios. There are
387 remaining scenario simulations. Historical/mixed-library results are
labelled separately and excluded from current-environment winner selection.
See Obsidian experiment 27 for the local progress and continuation rules.

- Open notebooks or copy cells from `docs/kaggle/`.
- Upload the appropriate ZIP from the workspace's `kaggle/packages/` folder.
- Existing upload ZIPs are self-contained snapshots with their original internal
  layout. Notebook launchers discover scripts by name and support either layout.
- A local reorganization does not update a dataset already attached to Kaggle.
- The Obsidian vault stays at its existing location. Start with `00 - Start here.md`.
- `docs/guides/file_moves.tsv` records every relocated file/folder.

Original challenge source: https://github.com/esa/SpOC2/tree/main/Morphing%20Rovers
