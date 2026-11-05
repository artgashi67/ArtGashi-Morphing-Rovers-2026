# Inspecting masks on teacher journeys

Run from the project folder:

```powershell
.\.venv\Scripts\python.exe "Morphing Rovers/searches/masks/inspect_teacher_masks.py"
```

The default candidate is `baselines/baseline_6_649377.npy`, matching the earlier
direct-teacher diagnostic. Only steering is supplied by the predictive teacher.
Mode requests, cooldown, mode selection, and all mask values remain unchanged.
Use `--candidate "path/to/candidate.npy"` to inspect another design explicitly.

## Record the new lookahead routes

```powershell
.\.venv\Scripts\python.exe "Morphing Rovers/searches/masks/inspect_teacher_masks.py" --teacher lookahead
```

This freezes the current four-step lookahead teacher and uses the saved
3.380890 network's original masks and mode requests. Results go in
`results/masks/lookahead_masks_<UTC timestamp>/`. It does not tune masks or train
the network. The direct-teacher mode and its original default remain available
when `--teacher` is omitted.

The recorder now also saves `mask_contribution.csv` automatically, so the
least-contributing form is calculated on the selected teacher's actual routes.
To recheck an existing recording separately:

```powershell
.\.venv\Scripts\python.exe "Morphing Rovers/searches/masks/inspect_mask_contribution.py" --recording "path/to/recording_folder"
```

`steps.csv` also includes target distance, heading error, and the chosen steering
command. `scenario_scores.csv` summarizes:

- Steps where all masks match poorly, including steps aligned within 15 degrees
  of the target. These are useful places to inspect terrain matching.
- Steps with cooldown active and a speed-factor gap above 0.05 between the active
  form and the best available form.
- Steps with target-heading error above 45 degrees.

These descriptive categories overlap; they do not prove what caused a failure
or how much time a different mask would save. Full routes are saved in
`routes.json` so they can be inspected later without rerunning the planner.

Direct-teacher result folders are named `results/masks/teacher_masks_<UTC timestamp>/`.

Start with these files:

- `mask_usage.csv`: movement steps using each mask, steps where it was best,
  and mean matching speed across all recorded patches. Ties have separate counts.
- `weakest_patches.png`: the 12 patches with the lowest best-available speed
  factor. Each panel lists all four factors. Repeated nearby steps can appear.
- `summary.json`: journey fitness, collections, matching statistics, and settings.

The remaining files preserve evidence for later experiments:

- `steps.csv`: one row per movement, including location, heading, cooldown,
  active mask, all four speed factors, and the best available factor.
- `weakest_patches.csv`: the 100 lowest best-available factors, with patch indices.
- `terrain_patches.npz`: arrays `patches` of shape `(steps, 11, 11)` and
  `speed_factors` of shape `(steps, 4)`. `patch_index` in the CSV selects the
  corresponding row in both arrays. These are the actual rotated, centre-relative
  terrain inputs used for mask matching, not the controller's 89 x 89 view.
- `scenario_scores.csv`: teacher fitness and collection result for each journey.
- `source_candidate.npy`: the unchanged source design for reproducibility.

Low active speed with high best-available speed suggests an existing form could
help, if morphing is allowed. Low best-available speed identifies terrain where
all four forms match poorly. The default cutoff of 0.5 is only a descriptive
filter; use `--poor-threshold` to change it.

Movement uses the active mode's speed before a possible morph in that step.
The diagnostic records that pre-switch mode. A best-available speed is a local
comparison, not a promise that switching would improve the whole mission.

Counts describe only these routes and weight long/slow journeys more heavily.
A rarely used mask could still be useful elsewhere. These recordings do not
establish that a mask can be safely replaced; any proposed change must be tested
on complete journeys. No masks are optimized by this script.

The script prints elapsed time, saves the plot without opening a window, and
plays the usual Windows notification when finished.
