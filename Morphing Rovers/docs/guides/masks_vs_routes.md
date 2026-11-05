# Compare small mask updates with terrain-aware steering

Run from `Projekti`:

```powershell
.\.venv\Scripts\python.exe "Morphing Rovers/searches/diagnostics/compare_masks_and_routes.py"
```

Use `--check-only` to check terrain extraction and movement ordering without
running either experiment. `--scenario-limit 1` gives a small pilot; the default
compares all 30 challenge scenarios.

## Repeat mask tuning on the improved routes

```powershell
.\.venv\Scripts\python.exe "Morphing Rovers/searches/diagnostics/compare_masks_and_routes.py" --reference-teacher lookahead
```

This uses `results/masks/lookahead_masks_20261105_170833_781606Z/` instead of
the old direct-teacher recording. Keep the same 16 proposals and 5% update size.
The four evaluated branches are unchanged masks with lookahead, proposed masks
with the same lookahead algorithm, unchanged actual network, and proposed masks
with that same actual network. The original direct teacher is not rerun here.

The steering algorithm and its four-step setting stay fixed. Actual paths can
still change when new masks change speed and influence the planner's choices.
Results are saved under `results/masks/mask2_lookahead_updates_<UTC timestamp>/`.
`--recording` can select another recording explicitly; lookahead recordings must
match the requested horizon. Both modes retain networks only by actual-network
fitness, independently of any teacher improvement.
`best_teacher_candidate.npy` separately retains the better mask design for use
with the lookahead teacher. It is not a claim that the neural network achieves
the teacher's score.

## Shared starting point

Both experiments start from the 3.380890 saved network and its existing four
masks. The common steering reference is the original predictive teacher.

The output folder is `results/teacher/mask_vs_route_<UTC timestamp>/`.
No previous run or source candidate is overwritten.

## Mask experiment

Implementation: `searches/masks/search_mask2_patch_updates.py`.

Choose up to 16 difficult recorded patches, taking at most one per journey and
visiting maps round-robin. Each proposal moves the current retained mask 2 by
5% toward one patch. Test the group of four masks on all 9,561 recorded patches.
Keep the proposal only if the mean best-available speed factor improves.

Other masks and all controller parameters remain fixed. `mask_search/trials.csv`
reports every proposal, its source patch, score, and acceptance. The final
screened candidate still needs full-journey testing; a patch improvement alone
does not establish improved mission fitness.

## Route experiment

Implementation: `searches/predictive/terrain_lookahead_teacher.py`.

Keep all original masks. Try the direct teacher's turn plus turns of -1, -0.5,
0, 0.5, and 1. Each command is normalized, where 1 is a 45-degree turn. Predict
four movement steps for each option, using the original predictive steering for
the later turns. Choose an option, execute only its first command, then replan.

The forecast uses local terrain speeds and follows the simulator's order:
measure speed using the current mode, process morphing/cooldown, move along the
old heading, and finally turn. Future morph requests are approximated by holding
the current network request constant; actual requests are reevaluated normally
during real movement. Future neural memory is not simulated by the planner.

Predicted mode patches are extracted from the **current 89 x 89 observation**.
The four-step limit keeps the sampling footprints inside that observation.
Map dimensions are used for boundary checks, but no future/global terrain is
queried. Setup checks compare local interpolation against the simulator at
several headings and at an offset predicted position.

The score combines simulated elapsed time, remaining distance divided by maximum
speed, and remaining heading error divided by the maximum turn. It is a simple
heuristic, not an exact travel-time estimate or global shortest-time planner.
There is no guarantee it improves on the original teacher.

## Fair comparisons

All branches use the same selected challenge scenarios:

| Branch | Masks | Steering |
|---|---|---|
| `original_teacher` | Original | Original predictive teacher |
| `mask_teacher` | Small-update mask proposal | Original predictive teacher |
| `route_teacher` | Original | Local terrain lookahead |
| `original_network` | Original | Saved neural network |
| `mask_network` | Small-update mask proposal | Same saved neural network |

Compare the first three branches to investigate which idea shows promise at
teacher level. Only the last two determine the retained exported network.
The route teacher is a diagnostic, not a chromosome or a newly trained network.
An improved teacher would still need a separate imitation-learning experiment.

The comparison tests one setting per method. A result does not establish which
entire family of methods is better. These are the same challenge scenarios,
not unseen validation maps, and local patch frequencies weight slow journeys
more heavily.

## Outputs

- `summary.json`: branch fitness, collections, runtime, and decisions.
- Five branch CSVs: one score and collection result per scenario.
- Five `*_routes.json` files: recorded routes for later inspection.
- `plots/map_1.png` through `map_6.png`: the three teacher branches side by side.
- `mask_search/trials.csv` and `proposed_candidate.npy`: patch-search history.
- `starting_candidate.npy` and `best_network_candidate.npy`: source and retained
  actual network, selected strictly by its actual-network mission fitness.

The script prints progress, saves the plots without opening windows, and plays
the Windows notification at completion.
