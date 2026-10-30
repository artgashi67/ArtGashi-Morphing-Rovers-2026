# Morphing Rovers

ESA's SpOC2 Morphing Rovers simulator, with our learning experiments and optimisation scripts.
Original challenge: https://github.com/esa/SpOC2/tree/main/Morphing%20Rovers

## Folder guide

| Location | Contents |
| --- | --- |
| `morphing_udp.py` | ESA simulator, controller, and evaluation code |
| `data/` | Terrain maps, scenario coordinates, and ESA example candidate |
| `baselines/` | Fixed comparison candidate and its verified score metadata |
| `searches/` | Search scripts, experiments, examples, and verification scripts |
| `results/` | Saved candidates and cached experiment scores |
| `results/kaggle/` | Default local output of the multi-seed script |
| `docs/` | ESA challenge description |

## Scripts

### Output-layer experiments: `searches/output/`

- `search.py`: continue output-layer hill climbing from `results/best_candidate.npy` (or ESA's example if absent).
- `search_output.py`: output-layer comparison from the fixed baseline; saves `results/best_output.npy`.
- `search_output_single_parameter.py`: empty starting file for the next single-parameter experiment.
- `kaggle_search.py`: independent multi-seed output searches with resumable checkpoints.
- `experiment.py`: steering-bias offset experiment and cached scores.

### Hidden-layer experiments: `searches/hidden/`

- `search_hidden_bias.py`: random mutations to the 40 `lin4` biases.
- `search_hidden_bias_specific.py`: controlled positive/negative changes to one `lin4` bias.

### Checks and analysis: `searches/diagnostics/`

- `check_best.py`: evaluate `results/best_candidate.npy`.
- `check_roundtrip.py`: verify that constructing and exporting a rover preserves its parameters and score.
- `compare_trajectories.py`: compare baseline and modified journeys on Map 4 and report distances.
- `verify_bias.py`: reproduce the isolated steering-bias test.

### Examples and shared setup

- `searches/examples/run_example.py`: evaluate and plot ESA's example.
- `searches/_paths.py`: shared folder paths and simulator import setup.

Run a script using VS Code's Run Python File button, or from `Projekti`:

```powershell
.\.venv\Scripts\python.exe "Morphing Rovers\searches\diagnostics\check_best.py"
```

The scripts resolve their files relative to the project, rather than the terminal's current folder.
The local search scripts use `winsound` for Windows notifications; the Kaggle script does not.

## Kaggle

Upload a ZIP of the project preserving this folder structure. The script is now
`searches/output/kaggle_search.py`; include the shared helper at
`searches/_paths.py` and preserve the folder structure.

```python
subprocess.run([
    sys.executable, "-u", str(script),
    "--runs", "10", "--trials", "10", "--first-seed", "44",
    "--output", "/kaggle/working/rover_results",
], check=True)
```

After extracting an updated ZIP, find the script with
`script = next(project.rglob("kaggle_search.py"))`.
Existing notebook versions and datasets retain their old files until explicitly updated.

## Keeping results

`baselines/` is a fixed reference; search scripts never overwrite it.
`results/best_candidate.npy` is the working winner and can be overwritten by `search.py`.
Commit selected candidates and metadata. Bulk multi-seed outputs are ignored by Git;
download or otherwise preserve Kaggle outputs before starting a new session.
