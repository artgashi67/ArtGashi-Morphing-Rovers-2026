---
type: experiment
tags: [rovers/experiment]
method: Differential evolution of eight coordinated steering directions
kind: Direct mission-score optimization
scope: 32 objective calls maximum on all 30 known scenarios
platform: Local CPU; Kaggle reproduction package available
status: complete
outcome: no_improvement_within_budget; selected fitness 3.087070 with 17 collections
---

# 50 - Optimize steering by actual mission fitness

[[00 - Start here|Project home]] · [[49 - Compare recorded memories and sequence training]] · [[07 - Differential evolution of mask scales]] · [[Algorithms in this project]]

## Why this is the next question

Recent training reduced copying error without beating the saved rover on actual
journeys. Experiment 49's sequence fit scored 3.629061 / 15, versus its matched
recorded-memory control at 3.266739 / 17 and working rover at 3.099549 / 20.

We now ask whether selecting changes by **actual complete-journey fitness**
helps more than selecting them by imitation loss. This experiment has no teacher
targets, Adam updates or gradients through the simulator.

Earlier independent random output changes already used actual scores; this is
not our first direct search. The change is a population-based adaptive search
over coordinated directions. We also used DE on mask scales earlier. Here its
search space is the steering row, with masks and all earlier layers fixed.

## Completed local result — 16 November 2026

The full prepared pilot ran locally using seed 44. All three references reproduced
their previous local scores. The search completed **32 objective calls**,
**34 distinct reference/search candidates**, and
**0 new-winner confirmations**: **1020 recorded scenario journeys**.
Runtime was **19.39 minutes**.

| Reference or selected candidate | Fitness (lower is better) | Collected |
|---|---:|---:|
| Working 0.95 | **3.099548920** | 20/30 |
| Previous fitness winner | **3.087069770** | 17/30 |
| Previous collection winner | **3.159890346** | 21/30 |
| Best DE objective proposal | **3.097947665** | 19/30 |
| Best changed DE proposal | **3.097947665** | 19/30 |
| Selected fitness winner | **3.087069770** | 17/30 |
| Selected collection winner | **3.159890346** | 21/30 |


This budget finds no better fitness or collection record. Do not extend this particular eight-direction search automatically. This is evidence against spending more on the same pilot setup, not proof that all direct optimization is ineffective.

There were **1** objective calls below the working
fitness and **0** below the previous fitness record.
These proposals are dependent products of one adaptive search, not independent
repetitions. New selected winners are saved, reloaded and confirmed case by case.
The best DE proposal includes the unchanged working rover as an eligible starting
point. Its improvement versus working is **0.05%**;
the overall selected fitness winner can instead be a preserved older reference.

For the best DE proposal, collections gained versus working: **M1 S1, M6 S1**.
Collections lost versus working: **M2 S3, M3 S4, M5 S4**. Its fitness improvement versus working:
**0.05%**. Both fitness and collection
choices remain available; the immutable working reference is unchanged.

Post-run checks verify every saved trial's steering-only scope, every completed
route's fitness and collection flag, the best-candidate copies, and all confirmation
cases. Maximum route-score reconstruction error: **0.000001242**.
No additional simulations were run to create the report or plots.

Run folder: `results/predictive/steering_mission_de_20261116_140632_523635Z/search/`.
Inputs and package checksum are retained in its parent folder. Full log: `run.log`.
`summary.json`, `report.json`, `comparison.csv`, `generation_progress.csv`, and
`best_search_scenario_comparison.csv` provide the comparisons without reading every log line.
`selected_scenario_comparison.csv` separately compares the overall fitness choice,
which can be an older reference, against working.
`best_search_candidate.npy` is the best proposal within DE. It can differ from
`best_candidate.npy`, which also considers the preserved historical references.
Use `searches/diagnostics/summarize_steering_mission.py RUN_FOLDER` to reproduce
the report and figures from the saved recordings.

[[mission_search_result_summary.json|Full optimizer result]] · [[mission_search_report.json|Verified interpretation]]

![[mission_search_comparison.png]]

![[mission_search_best_de_routes.png]]

## What the optimizer changes

The complete rover still has 19,133 values. Only **40 steering-output weights and
one bias** may change. Eight search coordinates specify coordinated changes to
those 41 numbers; this deliberately explores only an eight-dimensional subspace.

One coordinate shifts the raw steering bias. The other seven use leading
principal directions of the working rover's 40 observed features. The feature
data are the 11,192 observations from experiment 46; teacher targets are not
read when constructing directions.

Each scenario contributes equal weight when measuring feature variation. The
directions are centred and calibrated so a unit coordinate has **0.02 raw-command
RMS** on recorded observations. Before clipping, that corresponds to **0.9 degrees
RMS** of turn. This calibrates the search scale; it does not limit actual trajectory
changes or make that scale optimal. Combining coordinates can have larger effects.

The full coordinate box [-1, 1]^8 is checked against parameter bounds. Zero
coordinates reproduce the working rover exactly. This basis does not establish
which features are useful for driving and does not solve every representation
limitation. It simply provides a controlled small search space.

## Selection rule and budget

Every proposal is exported, saved, reloaded, then driven through **all 30**
scenarios by its native NN. The objective is the mean official fitness. Collection
counts are recorded separately; the fitness winner and collection winner can differ.

- Seed 44, eight population members, three generations after initialization.
- At most **32 objective calls**, including the unchanged working rover.
- All three reference rovers are freshly evaluated in the running environment:
  working 0.95, best saved fitness, and best saved collections.
- At most **34 distinct candidates** including these references, because the
  initial unchanged search member reuses its fresh reference evaluation.
- At most **two** extra full confirmations if new distinct winners emerge.
- Total maximum: **36 full candidate evaluations**, or **1,080 scenario journeys**.
- No polishing or automatic follow-up sweep. Early convergence or repeated
  candidates can reduce the actual number of simulations.

This is a limited pilot budget, not evidence that DE has converged to the best
possible steering weights. If there is no improvement, archive the result before
deciding whether a larger search is justified.

## Optional Kaggle reproduction

The local pilot is complete. These prepared Kaggle files remain available for
reproduction; rerunning them is not needed to obtain the results above.

1. Upload `kaggle/packages/rover_steering_mission_de.zip` as a new Kaggle Dataset.
   Suggested name: **rover-steering-mission-de**.
2. Attach that Dataset to a notebook. Use **CPU**.
3. Paste `docs/kaggle/kaggle_steering_mission_de_cell.py` into a code cell, or import
   `docs/kaggle/kaggle_steering_mission_de.ipynb` as the notebook.
4. Use **Save Version → Save & Run All** for a background run.
5. Download `steering_mission_de_seed_44.zip` from the notebook outputs.

Allow tens of minutes; runtime depends on the Kaggle environment and journeys.
The cell supports both automatically unpacked datasets and datasets retaining
the ZIP. It verifies the package manifest before running. All references are
measured in the current environment, rather than assuming local scores transfer.

Results go to `/kaggle/working/steering_mission_de_seed_44/`. A ZIP is created
even after a Python error, when partial results exist. Completed candidates and
cases are checkpointed. Restarting the cell in the same retained working folder
replays DE deterministically and reuses its caches; it does not restore SciPy's
internal optimizer state. A new Kaggle session needs downloaded checkpoints to
be supplied explicitly; background-run outputs are not automatically mounted as
the next session's working folder. Environment changes require a new output path.

## What to inspect after the run

- `summary.json`: fresh reference scores, selected winners, evaluation counts
  and confirmation checks. A partial run may not have this completion summary.
- `evaluations.json`: completed distinct candidates and their results.
- `objective_calls.json`: optimizer proposals, coordinates and measured scores.
- `candidates/`: complete candidate arrays, per-scenario scores and routes.
- `confirmations/`: repeat evaluations of any new selected winners.
- `best_candidate.npy`, `best_collection_candidate.npy`: selected copies.

Existing local champions and the working baseline are preserved. A Kaggle winner
must still be checked locally before replacing a local score record. These are
known optimization scenarios; no held-out-map generalization is claimed.

## Verification completed locally

- Package manifest and ZIP integrity pass.
- An isolated unpacked copy passes setup without access to local result folders;
  the dataset marker is found and the pasteable Kaggle cell passes syntax checks.
- Zero coordinates reconstruct the source exactly.
- The complete search box is inside chromosome bounds; steering-only exports
  and chromosome roundtrips pass.
- Calibrated direction Gram-matrix error is below 0.000000000000000004.
- A cheap analytic objective confirms the 32-call budget and identical proposal
  replay from the same seed in this environment.
- One saved perturbed rover ran Map 1 Scenario 1. Its score and collection flag
  reconstruct from its route, and requesting the completed case does not rerun it.
  This is an integration smoke test, **not a 30-scenario optimization result**.

Smoke-test run: `results/predictive/steering_mission_smoke_20261112_173311_846323Z/`.
Runner: `searches/predictive/search_steering_mission_de.py`.

DE implementation reference: [SciPy differential evolution documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.differential_evolution.html).
