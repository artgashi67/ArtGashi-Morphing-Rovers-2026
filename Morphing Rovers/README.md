# ESA Morphing Rovers

**Art Gashi - Algorithms Project**

Optimization of rover forms and steering for 30 ESA benchmark missions.
**Result: mean fitness 2.071405, with 28/30 samples collected.**

## Documentation

- [Presentation guide](PRESENTATION_GUIDE.md): a 5-7 minute technical walkthrough.
- [Technical report](PROJECT_OVERVIEW.md): objectives, representation, algorithms and conclusions.
- [Implementation guide](solution/docs/FUNCTIONS_AT_A_GLANCE.md): module objectives and function descriptions.
- [Benchmark results](solution/docs/RESULTS.md): comparisons, verification and limitations.
- [Attribution](solution/docs/ATTRIBUTION.md): data, reference ideas and implementation credits.

## Run

From the project directory, with Python installed:

```shell
python -m pip install -r solution/requirements.txt
python -m solution.run check
python -m solution.run plot
```

`check` validates the saved candidate and independent result records.
`plot` renders the recorded trajectories and forms. To run a fresh evaluation:

```shell
python -m solution.run evaluate --seconds 180
```

Evaluation checkpoints are written to `outputs/`. The reported benchmark used
PyTorch 2.11.0+cpu and NumPy 2.1.3; versions are recorded with the result.

## Structure

```text
morphing_udp.py        supplied simulator and controller architecture
data/                 terrain maps, mission coordinates and supplied example
PROJECT_OVERVIEW.md   technical report
PRESENTATION_GUIDE.md presentation outline and demonstration
solution/             candidate encoding, optimization, evaluation and reporting
  artifacts/          selected candidate, scenario results, routes and figures
  inputs/             terrain prototypes
  docs/               implementation guide, results and attribution
docs/project_target.json benchmark target configuration
```

The selected rover is `solution/artifacts/best_candidate.npy`. Its metadata,
30 scenario scores and independent repeated trajectories are stored beside it.
