# Morphing Rovers

ESA's SpOC2 Morphing Rovers simulator and our learning experiments.

## Completion target

Collect **all 30 samples** with an exported native rover and mean fitness
**at or below 2.10**. Keep any lower score with all 30. Confirm the saved candidate
with an independent full repeat and the public fitness entry point. Teacher
overrides do not satisfy completion. See `docs/project_target.json` and
`docs/guides/joint_mask_steering.md`.

## Start here

Our current mask work is in **`searches/masks/`**. Predictive steering and imitation
training live together in **`searches/predictive/`**.

| Task | Open this file |
|---|---|
| Fit new forms and adapt the steering network to their dynamics | `docs/guides/joint_mask_steering.md` |
| Search terrain-derived mask shapes by actual journey fitness | `searches/masks/search_mask_shape_missions.py` |
| Refine masks using the current 28-sample NN routes | `searches/masks/refine_native_journey_masks.py` |
| Continue conv2 on Kaggle from update 300 | `docs/guides/conv2_kaggle_continuation.md` |
| Continue saved conv2 and control models with Adam state | `searches/predictive/continue_conv2_training.py` |
| Compare learned convolutions and morph-request gates | `searches/predictive/compare_convolutions_and_morph_requests.py` |
| Compare frozen and learned lin2 terrain projection | `searches/predictive/compare_terrain_projection_training.py` |
| Expand state/memory training and test own-journey labels | `searches/predictive/expand_state_memory_training.py` |
| Compare broader state/memory training with a matched lin4 control | `searches/predictive/compare_state_memory_steering.py` |
| Verify and plot a completed mission-fitness search | `searches/diagnostics/summarize_steering_mission.py RUN_FOLDER` |
| Search steering directions using actual mission fitness | `searches/predictive/search_steering_mission_de.py` (completed pilot; Kaggle package also available) |
| Compare recorded-memory and sequence training | `searches/predictive/compare_sequence_steering.py` |
| Evaluate the four exact steering fits on actual journeys | `searches/predictive/test_approach_fit_journeys.py` |
| Diagnose the best fixed-feature fit and cost of forcing the approach turn | `searches/diagnostics/diagnose_approach_fit.py` |
| Compare ordinary and 3x approach-weighted steering training | `searches/predictive/compare_approach_weighting.py` |
| Test one steering correction during the failed approach | `searches/diagnostics/test_approach_steering_correction.py` |
| Inspect a failed working-rover journey from saved routes | `searches/diagnostics/inspect_working_failures.py` |
| Test second-convolution strength on the 0.95 working rover | `searches/predictive/test_conv2_scales.py` |
| Test two scales before merged Sigmoid on saved-NN journeys | `searches/predictive/test_merged_sigmoid_scales.py` |
| Trace close-feature pairs through the existing controller, offline | `searches/diagnostics/trace_feature_pairs.py` |
| Check distance-scale ambiguity and close-feature teacher disagreements offline | `searches/diagnostics/inspect_steering_representation.py` |
| Train one near-sample own-journey aggregation round with a matched control | `searches/predictive/train_near_sample_journeys.py` |
| Inspect a lost lin4 collection, teacher recovery and memory effects | `searches/diagnostics/inspect_lin4_lost_collection.py` |
| Train lin4 and steering together on recorded four-step examples | `searches/predictive/train_lin4_steering.py` |
| Evaluate the direct-fit output-only control on complete journeys | `searches/predictive/test_least_squares_control.py` |
| Diagnose remaining output-fitting room versus frozen features, offline | `searches/diagnostics/diagnose_steering_fit.py` |
| Compare nonlinear example importance and final activation separately | `searches/predictive/compare_nonlinear_influence.py` |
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

Best verified saved NN fitness: **2.138032 / 27 samples**.
Candidate: `baselines/best_deadline_27_2_138032.npy`.

Preferred collection choice: **2.184913 / 28 samples**.
Candidate: `baselines/best_deadline_28_2_184913.npy`.

Both have exact independent all-30 score/route confirmations. The 30-sample,
<=2.10 completion target is not met. The larger joint CNN/forms comparison
completed without a new trained improvement; see Obsidian experiment 61.

New selected records are independently repeated after saving and loading.
The immutable `WORKING_BASELINE` remains at **3.099549 / 20**. All previous
records are preserved. These results concern the 30 known scenarios.

### Earlier saved checkpoints

The earlier **19/30-collection alternative** has fitness **3.139301**:

```text
results/predictive/four_step_steering_20261106_144038_138607Z/best_collection_candidate.npy
```

Four-step teacher imitation changes only 40 steering weights and one bias.
Its all-30-case evaluation recovers Map 1, Scenario 2. This is 6.31% lower
fitness than the previous 19-collection checkpoint at **3.350656**, which remains
in `results/masks/mask2_lookahead_updates_20261105_171752_582126Z/best_network_candidate.npy`.
Keep the fitness winner and higher-collection alternative separately.

A new **21/30-collection alternative** has fitness **3.159890**:

```text
results/predictive/merged_sigmoid_scales_20261111_172834_700308Z/best_collection_candidate.npy
```

It scales terrain/state contributions before the merged Sigmoid by 0.9 using
existing weights/biases. No training, mask changes or teacher overrides.
All 30 saved-NN journeys were evaluated; scale 0.5 reached 3.898870 / 18.
The lower-fitness 3.087070 / 17 and previous 3.139301 / 19 remain preserved.
See Obsidian experiment 40 for scope, saturation checks and interpretation.

Nearby scales are also complete (Obsidian experiment 41): **0.85 gives
3.361858 / 15**, while **0.95 gives 3.099549 / 20**. The latter is a useful
compromise, within 0.404% of the original fitness and collecting three more
samples. Its saved candidate is:

```text
results/predictive/merged_sigmoid_scales_20261111_174948_211437Z/scale_0.95/candidate.npy
```

Only those 60 new journeys ran; earlier scales were verified and reused.
The original fitness winner and scale-0.9 collection winner remain unchanged.

The selected **working reference** for continued optimization is now
`baselines/baseline_sigmoid_0_95.npy` (**3.099549 / 20**), with source/score metadata
in the adjacent JSON. Import `WORKING_BASELINE` from the shared path helper for
new searches. It already contains the 0.95 adjustment. A finer test of total
scales 0.925 (3.223606 / 16) and 0.975 (4.424585 / 18) did not improve it.
See Obsidian experiment 42. Original best-fitness and best-collection records
remain separate from this user-selected starting point.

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

Latest completed search: the bounded direct-fitness DE pilot selected **3.087070 / 17**
for fitness and **3.159890 / 21** for collections.
32 objective calls; 1020 scenario journeys including fresh references
and new-winner confirmations; 19.39 minutes locally.
This budget finds no better fitness or collection record. Do not extend this particular eight-direction search automatically. This is evidence against spending more on the same pilot setup, not proof that all direct optimization is ineffective.
Run: `results/predictive/steering_mission_de_20261116_140632_523635Z/search/`.
Use `searches/diagnostics/summarize_steering_mission.py RUN_FOLDER` to verify and
plot saved results without new journeys. The Kaggle package remains available
for reproduction; another run is not required to obtain this result.

Latest training comparison: matched lin4-plus-steering fits use recorded memories
or current-network memories with gradients through 16 steps. Both use the same
11,192 examples and 100 Adam updates. Recorded-memory control scores
**3.266739 / 17**; sequence training scores **3.629061 / 15**.
Sequence training does not beat the matched recorded-memory control on mission fitness. Neither saved champion is replaced.
See Obsidian experiment 49 and `searches/predictive/compare_sequence_steering.py`.

Earlier exact-fit journey test: all four experiment-47 rows were exported and
evaluated on 30 native NN journeys each, without teacher overrides.
Ordinary exact fit: **3.149343 / 20**; Ordinary with forced target: **5.534472 / 7**; Near x3 exact fit: **3.577398 / 17**; Near x3 with forced target: **5.119584 / 13**.
Best fitness remains 3.087070 / 17 collections (original_fitness_winner); best collection remains 21/30 at 3.159890 (existing_collection_winner).
See Obsidian experiment 48 and `searches/predictive/test_approach_fit_journeys.py`.

Earlier offline fit check: exact linear fits lower the experiment-46 losses
about 10.7%, but the approach predictions remain +0.82 and -2.59 degrees versus
the successful -41.76-degree target. Enforcing that target raises the fitting
losses 15-16% and shifts other predictions about 8 degrees on average. Bounds and
independent optimality checks pass. No journeys or exports; see Obsidian
experiment 47 and `searches/diagnostics/diagnose_approach_fit.py`.

Earlier output-only training comparison: ordinary and 3x approach-example weighting share
11,192 observations from the 0.95 working rover, with the same 41 parameters,
100 Adam updates and 0.0001 learning rate. Results are **3.601783 / 15** and
**3.891836 / 17**; both lose to working **3.099549 / 20** and miss the inspected
case. Existing winners retained. See Obsidian experiment 46 and
`searches/predictive/compare_approach_weighting.py`; the dataset is saved for reuse.

Latest behaviour test: a single steering correction on Map 6 Scenario 3
recovers collection. Replacing movement 395's -4.53-degree turn with -41.76
degrees yields collection on movement 396, at distance 2.32. The unchanged
control reproduces the cached failure; prefix state, memory and NN outputs
match before the intervention. Saved NN scores retain their existing records.
See Obsidian experiment 45 and
`searches/diagnostics/test_approach_steering_correction.py`.

The earlier `inspect_working_failures.py` diagnostic ranks the ten failed
working-rover cases from saved routes and identifies this near-target loop;
see Obsidian experiment 44.

Latest layer test: conv2 weights/biases scaled on independent copies of the
0.95 working rover. Factors 0.9, 1.1 and 0.5 score **3.223476 / 17**,
**3.229069 / 18** and **3.945864 / 15**, all worse than working **3.099549 / 20**.
The stronger follow-up ran only 30 additional journeys; previous scores reused.
All new routes verified; saved winners retained. See Obsidian experiment 43
and `searches/predictive/test_conv2_scales.py` (`--scales 0.5` for that trial).

Earlier layer trace: `results/predictive/feature_pair_trace_20261111_171928_491470Z/`.
Five selected pairs and 90 reference snapshots match native/saved forwards
exactly. Reference Conv2 Hardtanh clips 73.88%; merged Sigmoid has 60.69%
low-slope units. These identify locations to test, not a proven fitness cause.
No new training, journeys or changes. See Obsidian experiment 39.

Latest offline representation check: `results/predictive/steering_representation_20261110_180245_949921Z/`.
Near teacher-command error is lower on average in matched cases (23.74 vs 26.37
degrees). There are 251 close cross-scenario feature pairs with teacher gaps at
least 22.5 degrees, but no exact duplicate vectors or proof of missing inputs.
No new training, journeys, or winner changes. See Obsidian experiment 38.

Latest targeted aggregation: `results/predictive/near_sample_journeys_20261110_174915_074232Z/`.
675 near-sample observations from the lin4 collector, mixed 50/50 with old examples,
reach 3.235728 / 17 versus matched old-only continuation 3.503135 / 13. Both recover
Map 3, Scenario 5. Existing 3.087070 / 17 and 3.139301 / 19 champions remain retained.
See Obsidian experiment 37 and `docs/guides/near_sample_journeys.md`.

Latest lin4 failure diagnostic: `results/teacher/lin4_lost_collection_20261110_174031_599302Z/`.
Map 3, Scenario 5 misses at 8.37 units (radius 6). Teacher steering from the
identical state at step 239 collects at 243 with the same design. Fixed source-path
recorded-versus-carried memory shifts commands by 1.48 degrees on average; this
probe does not establish memory mismatch as the cause. No new training or NN
improvement. See Obsidian experiment 36.

Latest hidden-layer test: `results/predictive/lin4_steering_20261110_173335_030654Z/`.
Train lin4 plus steering (1,681 parameters), with masks, activations and recurrent
weights fixed. After 100 one-step updates on recorded source memories, copying
MSE is 0.471038 but actual NN fitness is 3.467306 / 15 collections. Existing
checkpoints remain retained. See Obsidian experiment 35 and
`docs/guides/lin4_steering_training.md` for the memory-input limitation.

Latest cheap control: `results/predictive/least_squares_control_20261110_172856_336772Z/`.
Direct fitting lowers copying MSE to 0.447629 but worsens fitness to 4.045020
with 10/30 collections. Existing fitness and collection checkpoints remain
retained. See Obsidian experiment 34; no hidden-layer training was run.

Latest nonlinear comparison: `results/predictive/nonlinear_influence_20261110_171211_567520Z/`.
Fitness choice: Starting NN at 3.087070 / 17 samples. Collection choice: Ordinary training at 3.139301 / 19 samples. Same starting candidate/data/budget; ordinary control reused.
See Obsidian experiment 32 and `docs/guides/nonlinear_influence_comparison.md`.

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

## Convolution and morph-request pilot, 16 November 2026

learn_conv2_100 establishes a verified fitness record of 2.314890 / 26. Keep 2.331062 / 27 as the collection choice; the three tested morph gates worsen missions.
See Obsidian experiment 54. All nine new candidates drive all 30 native scenarios.
Fitness choice: **2.314890 / 26**; collection choice: **2.331062 / 27**.

## Conv2 Adam continuation, 16 November 2026

learn_conv2_300 improves the verified fitness record to 2.307824 / 27. Collection choice: 2.307824 / 27.
Same model/optimizer trajectories, batches 101–300, checkpoints 200/300.
See Obsidian experiment 55 for verified full-journey results.

## Kaggle conv2 results, 17 November 2026

500 updates wins: Kaggle **2.301502 / 28**, locally **2.300927 / 28**
with an exact independent 30-case repeat. Later checkpoints regress.
See completed Obsidian experiment 56. Previous candidates are preserved.

## Native mask checks, 17 November 2026

Four small mask candidates fail to beat **2.300927 / 28**. All four forms are
used regularly. The two failed cases still finish over 1,000 units away after
500 steps. Keep the current rover; see Obsidian experiment 57 and its plots.

## Mission-guided mask shapes, 18 November 2026

Eight shape controls, ten complete native candidate evaluations. Keep the original **2.300927 / 28** rover. None of the ten tested candidates improves mean fitness. This pilot does not justify a larger Kaggle run of the same search setup.
See Obsidian experiment 58 and `docs/guides/mask_shape_missions.md`.

## All-terrain mask comparison, 18 November 2026

The same eight-control pilot now uses all 9,506 recorded patches. Keep the current **2.300927 / 28** rover. The broader basis does not produce a selected improvement in this pilot.
See completed Obsidian experiment 59 and `--terrain-set all` in the mask-shape runner.

## Joint Kaggle comparison, 19 November 2026

The original/deadline-form conv2 comparison completed. All nine newly trained
checkpoints worsen their own starting fitness. Keep local **2.184913 / 28** and
the separate **2.138032 / 27** record. Kaggle's **2.181894 / 28** selection is an
existing candidate measured in that runtime, not a new trained model. The
30/30 and <=2.10 target remains unmet. See Obsidian experiment 61 and
`searches/diagnostics/inspect_joint_kaggle_results.py` for the audited import.
