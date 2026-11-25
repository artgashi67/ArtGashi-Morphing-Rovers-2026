# Implementation

The implementation optimizes four rover forms and steering parameters using
Differential Evolution. It retains the supplied simulator and chromosome format.
The selected candidate achieves **fitness 2.071405 and 28/30 collections**.

## Commands

Run from the project directory using the configured Python environment:

```shell
python -m solution.run demo
python -m solution.run check
python -m solution.run plot
python -m solution.run evaluate --seconds 180
```

Running `solution/run.py` directly with VS Code's Run button defaults to `demo`:
it checks the saved result and opens the route, mask and optimization images.
`check` validates saved evidence without opening images. `plot` regenerates and opens saved results. `evaluate` runs
the 30 native missions with a time budget and resumable case checkpoints.
Use `check --json` for the complete verification record.

## Modules

| Module | Objective |
|---|---|
| `controller.py` | Encode feedback steering and validate native chromosomes |
| `evaluation.py` | Evaluate missions, reconstruct scores and manage checkpoints |
| `spatial.py` | Fit mask proposals using estimated full-route travel time |
| `campaign.py` | Optimize masks and steering using Differential Evolution |
| `report.py` | Export verified results and generate figures |
| `import_results.py` | Validate completed search results and select a candidate |
| `run.py` | Provide the command-line interface |

`artifacts/` contains the selected rover, scenario tables, recorded routes,
search parameters and verification records. `inputs/prototypes.npy` contains
four terrain-derived form templates used by the optimizer.

Read the [technical report](../PROJECT_OVERVIEW.md),
[implementation guide](docs/FUNCTIONS_AT_A_GLANCE.md),
[benchmark results](docs/RESULTS.md) and [attribution](docs/ATTRIBUTION.md).

An optional structural search check is available with
`python -m solution.run campaign --check-only`. It validates candidate generation
without evaluating missions.
