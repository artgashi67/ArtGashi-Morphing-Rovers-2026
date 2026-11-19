# Search mask shapes using complete journeys

Runner: `searches/masks/search_mask_shape_missions.py`.

The starting rover is `baselines/best_conv2_kaggle_2_300927.npy`:
local fitness 2.300927075 and 28 collections. All its neural parameters stay fixed.

## What the eight numbers mean

Each of the four masks gets two adjustable numbers:

| Mask | Coordinate A | Coordinate B |
|---|---:|---:|
| 0 | 0 | 1 |
| 1 | 2 | 3 |
| 2 | 4 | 5 |
| 3 | 6 | 7 |

A controls a change toward the average selected terrain that this form matches
best. B controls a second pattern that varies across those patches, such as a
slope across the view. The code finds B from a covariance matrix after removing
the part already represented by A. This is a way of constructing useful shape
changes; it does not train a neural network.

Each direction is an array containing coordinated cell changes. The proposal is:

```text
new masks = original masks + x0 * direction0 + ... + x7 * direction7
```

For example, `x6 = 0.5` adds half the displayed mask-3 A-direction. It does **not**
multiply the entire mask by 0.5. Zero coordinates recover the original rover.
All four centre cells remain fixed. A direction with coefficient 1 has 20% of
its source mask's Euclidean norm; this is a chosen experimental step scale.

## Where directions come from

The verified experiment-57 recording contains 9,506 exact native movement patches.
`--terrain-set hard` (the default) uses the 4,479 patches where even the best
original mask gives a speed factor below 0.5. `--terrain-set all` includes all
9,506 patches, covering the full recorded range of matching difficulty.
Assign each selected patch to its best-matching mask. Each represented scenario has equal total
weight, so a longer recorded journey cannot dominate its group's average.

The all-terrain comparison changes this selection alone: the source NN, direction
norms, initial coefficient vectors, mission scoring and adaptive rule remain the
same. Both modes always evaluate every candidate on all 30 complete scenarios.
The observations come from existing routes; this does not sample entire maps or
establish performance on unseen terrain.

Terrain vectors are normalized to the current mask's norm before constructing
the directions. Their centre is then fixed to the original centre. These arrays
construct a search space; normalized terrain is never fed into the simulator.

## How the pilot chooses changes

1. Check the protected candidate, simulator, runtime and recorded-file hashes.
2. Verify zero reconstruction, parameter bounds across the search box, exact
   chromosome decoding, fixed neural values and fixed mask centres.
3. Test four individual A-direction changes at coefficient 0.5.
4. Test four mixtures: two coefficient vectors and their opposites, using 0.35
   magnitudes. This explores both signs of the B-directions and combinations.
5. Select the initial candidate with the best **actual mean mission fitness**
   among those retaining the baseline collections. If none does, use the best
   score as a search direction without declaring it a winner.
6. Try half and 1.5 times that candidate's coefficients, both from the original
   rover. This is the score-guided part of the bounded search.
7. Select a winner only if fitness improves and every original collection is
   retained. Save/load and independently repeat all 30 journeys before accepting.

There are at most 300 new candidate journeys, plus 30 for a selected winner's
confirmation. The verified same-environment baseline is reused. This pilot is
not differential evolution and does not claim to search the whole space.
These are known challenge scenarios, not unseen-map validation.

## Run and read the code

From the `Projekti` terminal:

```powershell
.\.venv\Scripts\python.exe "Morphing Rovers/searches/masks/search_mask_shape_missions.py" --prepare-only
```

Inspect `mask_shape_directions.png` in the printed results folder. Continue that
same folder with:

```powershell
.\.venv\Scripts\python.exe "Morphing Rovers/searches/masks/search_mask_shape_missions.py" --resume "PATH_PRINTED_ABOVE"
```

Without `--prepare-only`, a new run builds the basis and runs the whole pilot.
Resume requires identical settings, inputs and source. Completed scenario
checkpoints are reused. Result folders are ignored by Git; protected baselines
are not overwritten.

For the all-terrain comparison, add `--terrain-set all` to both commands:

```powershell
.\.venv\Scripts\python.exe "Morphing Rovers/searches/masks/search_mask_shape_missions.py" --terrain-set all --prepare-only
.\.venv\Scripts\python.exe "Morphing Rovers/searches/masks/search_mask_shape_missions.py" --terrain-set all --resume "PATH_PRINTED_ABOVE"
```

Read `candidate_at` first, then `initial_designs`, the nested `evaluate` function,
and finally `build_basis`. The first three show how eight numbers become a rover
and how its actual performance drives the next comparison.

Outputs include the basis plot and arrays, every candidate, scores and routes,
`trials.json`, the adaptive plan, a comparison plot, and `summary.json`.
