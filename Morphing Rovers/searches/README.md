# Experiment scripts

| Folder | Purpose |
|---|---|
| `masks/` | Mask matching, usage, contribution, scaling, and terrain-average experiments |
| `predictive/` | Direct teacher, sample collection, imitation training, and training comparisons |
| `output/` | Earlier random output-layer and steering-parameter searches |
| `hidden/` | Earlier hidden-layer bias experiments |
| `diagnostics/` | General checks, controller-output inspection, and trajectory comparisons |
| `examples/` | ESA example runner |

Keep new mask work in `masks/` and predictive-training work in `predictive/`.
Use the result category constants from `_paths.py` when saving new output.
The project README lists the current entry points and saved candidates.

`predictive/continue_conv2_training.py` restores the saved fixed-CNN and conv2
models and Adam states at update 100, verifies counters and original batch
schedule, and trains only new batches 101–300. Four new checkpoints receive
full native evaluations; existing 100-update results are reused. Selected new
records receive complete independent repeats. See experiment 55.

`predictive/compare_convolutions_and_morph_requests.py` tests three fixed morph
request gates separately from first- or second-convolution learning. CNN arms
share state/memory/steering training and exact 16-step window batches; only the
selected convolution's trainability differs. Replays verify old/own examples
and cache disk-backed terrain images. Checkpoints at 25/100 updates drive all
30 native cases, with scope/export checks and independent new-record repeats.
Use `--phase morph|cnn|all` or `--resume FOLDER`. See completed experiment 54.

`predictive/compare_terrain_projection_training.py` compares 5,321-parameter
state/memory/steering training with 15,561-parameter training that also learns
lin2. Both reuse the same verified 50/50 old/own-journey dataset. CNN features
are cached before lin2; shared initial predictions and gradients must match.
Checkpoints at 25/100/300 updates drive all 30 native cases. Exports enforce
scope and bounds; new selected records receive independent full repeats.
`--check-only` verifies cache/matching/gradients; `--resume FOLDER` checks
provenance and reuses finished work. See experiment 53 for the completed result.

`predictive/expand_state_memory_training.py` tests further state/memory training
against a matched 50/50 old/own-journey mixture. It uses the same hybrid labels
as experiment 51. Both 5,321-parameter models get checkpoints at 25/100/300
additional updates. Every checkpoint drives 30 native journeys; new selected
records receive independent complete repeats. `--source VERIFIED.npy` requires
adjacent provenance JSON. `--collect-only` verifies examples and terrain cache;
`--resume FOLDER` checks provenance and reuses completed work. Experiment 52
records the completed comparison and current decision.

`predictive/compare_state_memory_steering.py` compares a fresh 1,681-parameter
lin4/steering sequence control with a 5,321-parameter state/memory/steering fit.
It verifies source inputs, caches fixed lin2 terrain outputs, requires a separate
small-sequence gradient/learning gate, then trains both for 100 Adam updates at
0.0001 with identical loss and 16-step gradient truncation. Each exported saved
NN drives all 30 cases. `--check-only` prepares inputs and runs the small probe
only; `--resume FOLDER` checks provenance and reuses completed cases.
Experiment 51: control **3.607776 / 15**, broader **3.038392 / 20**. A separate
public-fitness repeat confirms all 30 winning routes exactly. Protected winner:
`baselines/best_state_memory_3_038392.npy`. Working reference and previous
fitness/collection records remain preserved. This is known-scenario validation.

`diagnostics/summarize_steering_mission.py RUN_FOLDER` checks every completed
candidate's saved score and routes, verifies scope and winner confirmations, and
writes comparison CSVs, a generation-progress table and plots. It runs no new
simulations. Use the search folder containing summary.json, locally or from
downloaded Kaggle results in the matching evaluation environment.

`predictive/search_steering_mission_de.py` prepares and runs a direct-fitness
DE search in eight coordinated steering-output directions. Basis construction
uses observed features, without teacher targets. Every saved proposal drives all
30 cases; fresh reference tests avoid assuming local scores transfer to Kaggle.
Fixed budget: 32 objective calls, up to 34 distinct reference/search candidates,
and at most two independent full winner confirmations. Original references are
preserved. `--make-package NEW_ZIP` creates an immutable upload snapshot;
`--bundle INPUT_FOLDER --check-only` validates exports without simulating;
`--bundle INPUT_FOLDER --output NEW_FOLDER` runs the search. `--resume FOLDER`
deterministically replays DE with candidate/case caching in the same environment.
Kaggle cell/notebook: `docs/kaggle/kaggle_steering_mission_de*`. Experiment 50
is complete: fitness choice 3.087070 / 17, collection choice 3.159890 / 21. No automatic extra sweep.

`predictive/compare_sequence_steering.py` compares two 1,681-parameter lin4 and
steering fits on the same working-rover observations and labels. One uses saved
source memory; the other carries current-network memory through full recorded
cases and detaches gradients every 16 steps. Both get 100 Adam updates at
0.0001 with equal-case raw-MSE weights and gradient norm limit 1. Each saved
candidate drives all 30 native evaluation journeys. `--resume FOLDER` preserves
completed input replays and case evaluations; deterministic training replays.
`--check-only` prepares and trains without evaluation journeys. Sensor inputs
remain recorded in training; simulator physics is not differentiable here.
Experiment 49: control **3.266739 / 17**, sequence **3.629061 / 15**.
Sequence training does not beat the matched recorded-memory control on mission fitness. Neither saved champion is replaced.

`predictive/test_approach_fit_journeys.py` exports the four experiment-47
coefficient vectors into saved float32 steering rows, checks native forwards and
unchanged parameter scope, then evaluates all 30 actual NN journeys for each.
No teacher overrides or additional training. Completed case checkpoints support
`--resume FOLDER`; existing verified control results are reused. Experiment 48
records the outcomes. Best fitness remains 3.087070 / 17 collections (original_fitness_winner); best collection remains 21/30 at 3.159890 (existing_collection_winner).

`diagnostics/diagnose_approach_fit.py` uses the saved experiment-46 dataset and
both loss-weight arrays to solve exact linear fits, then forces the verified
approach target with one equality. It checks bounds, stationarity and an
independent null-space solution, and reports changes to other recorded examples.
No simulator journeys or rover exports; experiment 47 explains the fitting room
and the tradeoff that supports testing lin4 with the steering output next.

`predictive/compare_approach_weighting.py` compares ordinary training with 3x
relative weight on examples within 44 units of the sample. Both start from the
same 0.95 working rover and share its newly observed examples: direct geometric
aiming near the sample and four-step advice farther away. Each case retains
equal total loss weight. Only 41 steering-output parameters train, for 100 Adam
updates at 0.0001 by default; both saved NNs receive all 30 actual journey tests.
Collection checkpoints and `--resume FOLDER` preserve completed work.
Experiment 46 records the matched comparison: both trained candidates worsen
the working rover; the shared dataset and fixed-state probe are retained.

`diagnostics/test_approach_steering_correction.py` replays Map 6 Scenario 3,
verifies the original path and recurrent memory, then replaces only the turn
at movement 395 with direct geometric aim. The NN resumes on movement 396.
It records both routes, correction-point tensors, commands, geometry and a plot.
Experiment 45 reports collection at movement 396 after the intervention;
the saved NN's parameters and overall score remain as previously measured.

`diagnostics/inspect_working_failures.py` ranks the selected working rover's ten
cached failures by closest approach, verifies recorded motion/turns and scores,
and plots the nearest miss against a saved NN that collects in that same case.
It writes per-step geometric diagnostics without executing suggestions, running
new journeys or changing candidates. Experiment 44 explains the near-target
looping and the limits of this descriptive comparison.

`predictive/test_conv2_scales.py` tests second-convolution factors 0.9 and 1.1
on independent copies of `WORKING_BASELINE`. Only conv2.weight and conv2.bias
change. It checks exports and native forwards, measures clipping on ten fixed
observations, then evaluates saved candidates on all 30 scenarios. Existing
working, best-fitness and best-collection references are verified and reused.
Use `--resume FOLDER` to continue this default test after interruption.
Experiment 43 groups those trials with the stronger `--scales 0.5` follow-up.
All three scales worsened the working rover; saved references remain retained.

`predictive/test_merged_sigmoid_scales.py` scales lin2.weight, lin3.weight
and lin3.bias together, checking exports and ten fixed observations before
evaluating each saved NN on all 30 scenarios. Default scales are 0.9 and 0.5;
`--scales 0.85 0.95 --reuse PREVIOUS_RUN` tests neighbours while including
verified previous results without rerunning their journeys. No fitting or
teacher override. Source, library, candidate, score and route checks guard reuse.
To resume, retain the original scale/reuse arguments and add `--resume FOLDER`.
Obsidian experiments 40-41 record the separate fitness, compromise and collection
choices, including scale 0.95 at 3.099549 / 20 and scale 0.9 at 3.159890 / 21.

`WORKING_BASELINE` in `_paths.py` points to the selected scale-0.95 rover,
`baselines/baseline_sigmoid_0_95.npy` (3.099549 / 20). Use independent copies for
new optimization experiments; historical fixed-reference scripts retain their
defaults. The scale runner follows validated previous-run links to reuse
inherited result folders. Experiment 42 records the 0.925/0.975 refinement.

`diagnostics/trace_feature_pairs.py` reconstructs five close-feature pairs and
90 reference snapshots, retaining intermediate tensors while matching native
Controller.forward and recorded features/commands. It measures activation
contraction and saturation without training or new journeys. See Obsidian
experiment 39 for results and why saturation alone is not proof of poor driving.

`diagnostics/inspect_steering_representation.py` analyzes existing source-NN
examples by physical distance and finds exact nearest feature vectors from
different scenarios. It reports teacher-label disagreements and state-only
distance-scale examples without training or simulator evaluations. See Obsidian
experiment 38 for the matched-case result and interpretation limits.

`predictive/train_near_sample_journeys.py` collects four-step teacher advice
within 44 units on the lin4 NN's own journeys, reusing verified diagnostic
examples. It compares an old-only continuation with 50/50 old/near-example loss,
using identical starts and 100 extra updates, then evaluates both saved networks
on all 30 cases. See `docs/guides/near_sample_journeys.md` and Obsidian experiment
37. `--collect-only` stops after labels; `--resume FOLDER` reuses completed work.

`diagnostics/inspect_lin4_lost_collection.py` inspects one collection lost after
lin4 training (default Map 3, Scenario 5). It verifies the failed NN path, observes
teacher advice, compares recorded versus carried memory on fixed source inputs,
and tests one identical-state teacher recovery. It performs no training; see
Obsidian experiment 36 for the near-miss finding and limits of the memory probe.

`predictive/train_lin4_steering.py` trains lin4 plus the steering row (1,681
parameters) on the existing four-step examples. Masks, earlier layers and
recurrent weights stay fixed. It caches inputs before lin4 and fixed source-memory
contributions, then evaluates the saved NN on complete journeys. See
`docs/guides/lin4_steering_training.md` and Obsidian experiment 35 for the
one-step memory limitation. Use `--resume FOLDER` to reuse prepared inputs and
completed evaluations, or `--check-only` to stop before new journeys.

`predictive/test_least_squares_control.py` inserts the offline diagnostic's 41
direct-fit steering coefficients into a copy of the source NN, then evaluates
the saved chromosome on all 30 journeys. `--resume FOLDER` reuses finished cases.
It performs no hidden-layer training; see Obsidian experiment 34 for the result.

`diagnostics/diagnose_steering_fit.py` solves the fixed-feature steering raw-MSE
fit offline using the same scenario weighting and coefficient bounds. It checks
remaining output-fitting room without running journeys or promoting a candidate.
See Obsidian experiment 33 for the bottleneck audit and proposed next tests.

`predictive/compare_nonlinear_influence.py` compares fixed nonlinear example
importance with a final Tanh-to-Softsign activation change, separately. It reuses
the four-step dataset and verified ordinary-training control. `--check-only`
prepares and checks both candidates; `--resume FOLDER` evaluates the new NN
journeys. See `docs/guides/nonlinear_influence_comparison.md`.

`predictive/train_four_step_steering.py` collects four-step teacher labels while
the fixed current NN drives, trains only its 40 steering-output weights and bias,
then tests saved 25/100-update checkpoints on full journeys. Use `--collect-only`
to stop after examples or `--resume FOLDER` to continue the same experiment.
See `docs/guides/four_step_steering_training.md` for the stages and limits.

`diagnostics/diagnose_lost_sample.py` compares the previous and current saved
neural-controller journeys, observes four-step teacher recommendations at the
current controller's states, and tests steering takeovers with identical prefix
state and memory. It changes no masks or weights and performs no training.

`masks/search_mask_coverage.py` searches individual mask values against the saved
terrain observations, with protected-match penalties and scenario-balanced
coverage. Each mask search starts independently from the original teacher.
Use `--screen-only`, then `--resume FOLDER --evaluate-top 2` for full teacher
verification of at most two eligible proposals. The method and its limits are
explained in `docs/guides/mask_coverage_search.md`.

`diagnostics/diagnose_mask_route_changes.py` analyzes existing mask-trial routes:
actual step counts, speed, distance, steering divergence, and both masks on the
same baseline patches. It reconstructs a few four-step decisions without driving
new rover journeys. Default: mask 3 at 25%, focused plot for Map 4, Scenario 2.

`predictive/continue_conv2_kaggle.py` builds a self-contained upload package and
continues both 300-update model/Adam states to 500/750/1000 on CPU. Terrain arrays
are rebuilt losslessly from maps/positions, with complete original hash checks.
Fresh runtime controls, saved checkpoints, rolling-state recovery, independent
winner repeats and best-candidate tracking are included. See
`docs/guides/conv2_kaggle_continuation.md` and prepared experiment 56.

`diagnostics/inspect_conv2_kaggle_results.py ARCHIVE --output IMPORTED_FOLDER`
imports and independently verifies completed conv2 Kaggle results. Uploaded
source snapshots are hashed, never executed. `--local-check` checks the selected
rover with native local journeys and an exact independent repeat before saving
a local record. Completed experiment 56 selects the 500-update candidate.

`masks/refine_native_journey_masks.py` observes exact native movement patches
from the protected 28-sample NN, verifies unchanged reference routes, and screens
four independent small mask-cell proposals. Eligible edits get all 30 native
journeys. `--reuse-screen FIRST_RUN_FOLDER` checks quarter/half mask-3 edits
without repeating the baseline. `--resume RUN_FOLDER` checks provenance and
reuses finished work. Experiment 57 rejects the four new candidates; keep 2.300927 / 28.

`masks/search_mask_shape_missions.py` constructs two terrain-derived shape
directions per mask and selects eight initial plus two adaptive designs using
complete native mission fitness. NN and mask centres stay fixed. `--prepare-only`
builds and validates the basis; `--resume FOLDER` continues checkpointed work.
See completed experiment 58 and `docs/guides/mask_shape_missions.md`.

Mask-shape runner: `--terrain-set hard|all` selects which recorded patches
construct the basis. Both always score full native journeys on all 30 cases.
Experiment 59 is the matched all-terrain comparison; use the same flag on resume.

## Joint forms and steering

`predictive/fit_joint_rover_masks.py` differentiates the official mask speed on
all recorded native patches, with case weighting, coverage protection and an
optional `--deadline-penalty`. These proposals require actual mission evaluation.
`predictive/adapt_steering_to_masks.py` records current-form native journeys,
labels them without driving overrides, and trains state/recurrent/steering
weights against a matched original-mask control. Optional `--learn-conv2` also
learns the second convolution from reconstructed raw views. Scope, bounds,
native export, full journeys and independent leader repeats are checked.
`predictive/joint_cnn_kaggle.py` packages/runs the portable follow-up with fresh
runtime references and 100/300/500-update checkpoints. See experiment 60 and
`docs/guides/joint_target30_kaggle.md`. Target: native 30/30 and <=2.10.

## Audit imported joint results

`diagnostics/inspect_joint_kaggle_results.py RESULT_ZIP` preserves raw files and
audits the package manifest, source hashes, candidate scope/decoding, all case
scores, saved-route collection/fitness, and selected independent confirmations.
It compares identical fingerprints across runtimes and classifies failure
geometry offline. No attached script, training or new missions are executed.
The completed joint CNN campaign is recorded in Obsidian experiment 61.
