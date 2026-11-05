# Mask 2: average difficult terrain experiment

Run from the project folder:

```powershell
.\.venv\Scripts\python.exe "Morphing Rovers/searches/masks/test_mask2_average_terrain.py"
```

For the patch calculation only, add `--check-only`. This does not simulate journeys
and does not produce a tested best network.

## What the average means

The recording contains 9,561 patches of shape 11 x 11. Select patches where even
the best of the four existing masks has speed factor below 0.5. There are 5,750
such patches in this recording.

`patches[difficult].mean(axis=0)` averages corresponding cells across patches,
producing one 11 x 11 shape. It does not average a patch down to one number.
Every selected patch has equal weight; a slow journey can contribute more
examples, and opposite slopes can cancel. This is a first prototype, not an
established optimum or a terrain classification system.

## What gets tested

Starting from a fresh copy each time, change only mask 2:

```text
new mask = (1 - amount) * original mask + amount * average difficult terrain
```

Amounts are 0, 0.1, 0.25, 0.5, and 1. Bounds are checked, and saved mask values
use the simulator's float32 precision. The other masks and the entire network
stay fixed. The source is the current 3.380890 Kaggle winner, not an assumed
hard-coded fitness. The unchanged source is reevaluated locally for comparison.

The average supplies a proposed shape. The checker remains **every original
recorded patch**, including the easier terrain. Each blend is scored by the
mean best-available speed factor from the group of four masks.

The best blend by that screen is then compared against the unchanged source on
30 direct-teacher journeys and separately on 30 actual-network journeys.
Only actual-network fitness determines the retained network candidate.
Other blends do not receive full journey tests in this experiment. No improvement
on the recorded patches means the script keeps the unchanged source immediately.

These are fresh simulations on the same challenge scenarios, not unseen maps.
The teacher's score is a diagnostic, not the exported candidate's fitness.

## Saved outputs

Each run creates `results/masks/mask2_average_<UTC timestamp>/` with:

- `average_difficult_terrain.npy`: the proposed 11 x 11 average shape.
- `difficult_patch_indices.npy`: indices of every patch used in the average.
- `patch_screen.csv`: all blend results on recorded patches.
- `mask_comparison.png`: original mask, averaged terrain, and proposed mask.
- `starting_candidate.npy` and `proposed_candidate.npy`: both full chromosomes.
- `summary.json`: settings, screening results, and journey results if evaluated.
- `teacher_original.csv`, `teacher_modified.csv`, `network_original.csv`, and
  `network_modified.csv`: scenario results when a promising blend is evaluated.
- `best_network_candidate.npy`: the better actual network, or the unchanged one
  if rejected. This is saved only when running without `--check-only`.

Existing result folders are not overwritten. The script prints progress, reports
elapsed time, and plays the Windows notification when done.
