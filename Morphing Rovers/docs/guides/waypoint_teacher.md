# Larger-view waypoint teacher

The planner and checker are separate from neural-network training.

## How a teacher's behavior reaches the network

For each recorded moment, save what the student network receives and the
teacher's recommended steering command. For example:

```text
Network currently predicts:  +0.2
Teacher recommends:          -0.5
Squared prediction error:    (0.2 - (-0.5))^2 = 0.49
```

Backpropagation computes how the network's parameters affect that error. Adam
updates parameters so the prediction can move toward the teacher's answer.
Repeat across many examples, then evaluate the network driving by itself.
During that evaluation, no teacher supplies commands.

The planned road supplies the teacher's turn label. It is not secretly inserted
as an extra network input. The challenge's network already gets terrain, rover
state, and recurrent memory. Its architecture and chromosome remain fixed.

Our existing training only adjusts the steering output's 40 weights and one
bias. Earlier layers produce 40 fixed features. If those features do not retain
the information needed for the planner's decisions, that output layer cannot
copy every decision. A teacher improvement does not automatically become a
trained-network improvement. Training earlier layers would be a separate,
more substantial experiment, especially for recurrent sequences.

## What the new teacher does

- Sample the currently visible terrain on a 9 x 9 grid, with 8-unit spacing.
  Grid centers cover offsets -32 to +32; rotated mask footprints remain inside
  the 89 x 89 observation.
- Estimate travel time along neighboring grid edges using the predicted
  post-command form's terrain-matching speed. Include a turning penalty.
- Search over grid position and incoming direction using Dijkstra's algorithm.
- If the sample is outside the local grid, choose a forward exit using local
  travel cost plus an optimistic remaining-distance estimate. No hidden terrain
  is queried. This is local planning, not a global optimal-route guarantee.
- Store the selected route as world-coordinate waypoints and steer toward them.
  Movement still happens along the old heading before each turn.
- Replan after six controller calls, a predicted form change, drift from the
  route, substantial movement from the plan's origin, or approach to its end.
- Use the existing four-step teacher near collection and if planning fails.

The graph costs approximate motion. They assume a fixed form within one plan,
do not simulate future neural morph requests/cooldowns, and use a turn penalty
rather than exact curved trajectories. Actual simulation still obeys all rover
limits. Waypoint following may cut across planned bends; full-journey checks
decide whether this approximation is useful.

## Pilot result

Map 1, Scenario 1, using the same candidate and original masks:

| Teacher | Fitness | Collected |
|---|---:|---|
| Four-step lookahead | 1.879255 | Yes |
| Larger-view waypoints | 2.016059 | Yes |

The waypoint journey took 31.5 seconds to compute and planned 86 times across
281 controller calls. The pilot was worse on this scenario.

## Full result and decision

Kaggle run `waypoint_comparison_20261105_174918_833383Z` recomputed both
teachers on all 30 scenarios:

| Teacher | Average fitness | Collections | Computation seconds |
|---|---:|---:|---:|
| Four-step lookahead | **1.738586** | 28/30 | 152.3 |
| Larger-view waypoints | 2.111872 | 28/30 | 888.1 |

Retain the four-step teacher. Waypoints worsen fitness by 21.47%, improve one
scenario, and worsen 29. Both miss Map 2 / Scenario 1 and Map 3 / Scenario 3.
The waypoint method computes 5.83 times longer and replans every 3.55 controller
calls on average, because its other triggers can fire before the six-call limit.
There are no failed plans. No network was trained, and the actual-network
checkpoint remains unchanged.

The imported output is in `results/kaggle/waypoint_comparison_20261105_174918_833383Z/`.
`comparison.csv` contains paired scenario scores; `verification.json` records
ZIP integrity, candidate equality, CSV/summary agreement, and trajectory limits.
The six pictures under `plots/` compare all routes.

Possible causes include coarse grid costs, a fixed-form planning assumption,
and the difference between a planned road and the movement of its follower.
The comparison does not isolate these causes. Inspect one poor journey before
changing planner settings; this result does not reject longer planning in general.

## Kaggle full comparison

- Dataset ZIP: workspace `kaggle/packages/rover_waypoint_teacher.zip`.
- Notebook: `docs/kaggle/kaggle_waypoint_teacher.ipynb`.
- Pasteable code: `docs/kaggle/kaggle_waypoint_teacher_cell.py`.
- Attach the dataset, use CPU, then Save Version / Save & Run All.

Kaggle recomputes the four-step reference in the same environment using
`--fresh-reference`; it does not compare its score directly with a Windows
score. Both teachers use the original masks, because those currently give the
best lookahead-teacher result. The separate 3.350656 neural-network winner is
preserved and is not replaced by a teacher diagnostic.

The notebook writes a timestamped result folder under `/kaggle/working/` and
creates a downloadable result ZIP. It saves both policies' scenario CSVs,
complete routes, replan counts, summaries, and per-map comparison pictures.
GPU selection does not accelerate this CPU implementation.

## Local commands

```powershell
.\.venv\Scripts\python.exe "Morphing Rovers/searches/diagnostics/compare_waypoint_teachers.py" --check-only
```

For another pilot, add `--scenario-limit 1`. For a full local run, omit that
limit. By default local runs reuse a verified reference only when candidate,
horizon, and library versions match. Add `--fresh-reference` to simulate both
policies again.

Source files:

- `searches/predictive/waypoint_teacher.py`: planner and follower.
- `searches/diagnostics/compare_waypoint_teachers.py`: comparison and plots.

No imitation training or mask optimization is performed by this checker.
