# Benchmark results

**Selected result: mean fitness 2.071405, with 28/30 samples collected.**
The fitness target of at most 2.10 is achieved. Collection remains unsuccessful
on Map 2/Scenario 1 and Map 3/Scenario 3.

## Controller comparison

Both campaigns used the same Kaggle evaluation environment and all 30 missions.

| Controller | Starting fitness | Optimized fitness | Samples collected |
|---|---:|---:|---:|
| Feedback steering | 2.138100 | **2.071405** | **28/30** |
| Learned neural network | 2.173071 | 2.089808 | 28/30 |

Each campaign used population 12, eight generations, mutation 0.8 and crossover
0.7: 108 objective evaluations per controller. Seeds were 44 and 45.
The selected feedback result improves fitness by approximately **3.12%** over
its starting candidate. The different seeds mean this comparison does not
isolate controller type statistically.

## Verification

- Selected chromosomes satisfy the native bounds and decode/export exactly.
- Independent all-30 evaluations reproduce both leaders' scores and trajectories.
- Collection flags and scenario fitness were reconstructed from recorded positions.
- Candidate, simulator and dataset identities are retained with the measurements.

The full-precision selected fitness is **2.0714046478271486**.
Measurements used **Kaggle CPU, PyTorch 2.11.0+cpu, NumPy 2.1.3,
torchvision 0.26.0+cpu and Python 3.13.18**.

## Result files

| Files in `solution/artifacts/` | Content |
|---|---|
| `best_candidate.npy`, `best_candidate.json` | Selected chromosome and metadata |
| `scenarios.csv`, `confirmation_scenarios.csv` | Original and repeated scenario scores |
| `routes.json`, `confirmation_routes.json` | Independently repeated trajectories |
| `trajectories.png`, `masks.png` | Route and form figures |
| `search_summary.json`, `search_parameters.json` | Search outcomes and selected parameters |
| `evaluation_identity.json`, verification JSON files | Runtime, input identities and validation records |

## Limitations

The two remaining unsuccessful missions limit collection to 93.3%.
All benchmark missions were available during optimization, so these results
measure performance on the known challenge cases. Unseen-terrain performance
and global optimality have not been established.
