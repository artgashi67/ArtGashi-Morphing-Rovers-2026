# Experiment scripts

| Folder | Purpose |
|---|---|
| `masks/` | Mask matching, usage, contribution, scaling, and terrain-average experiments |
| `predictive/` | Direct teacher, sample collection, imitation training, and training comparisons |
| `output/` | Earlier random output-layer and steering-parameter searches |
| `hidden/` | Earlier hidden-layer bias experiments |
| `diagnostics/` | General checks, controller-output inspection, and trajectory comparisons |
| `examples/` | ESA example runner |

Keep new mask work in `masks/` and predictive-training work in `predictive/`.
Use the result category constants from `_paths.py` when saving new output.
The project README lists the current entry points and saved candidates.

`predictive/train_four_step_steering.py` collects four-step teacher labels while
the fixed current NN drives, trains only its 40 steering-output weights and bias,
then tests saved 25/100-update checkpoints on full journeys. Use `--collect-only`
to stop after examples or `--resume FOLDER` to continue the same experiment.
See `docs/guides/four_step_steering_training.md` for the stages and limits.

`diagnostics/diagnose_lost_sample.py` compares the previous and current saved
neural-controller journeys, observes four-step teacher recommendations at the
current controller's states, and tests steering takeovers with identical prefix
state and memory. It changes no masks or weights and performs no training.

`masks/search_mask_coverage.py` searches individual mask values against the saved
terrain observations, with protected-match penalties and scenario-balanced
coverage. Each mask search starts independently from the original teacher.
Use `--screen-only`, then `--resume FOLDER --evaluate-top 2` for full teacher
verification of at most two eligible proposals. The method and its limits are
explained in `docs/guides/mask_coverage_search.md`.

`diagnostics/diagnose_mask_route_changes.py` analyzes existing mask-trial routes:
actual step counts, speed, distance, steering divergence, and both masks on the
same baseline patches. It reconstructs a few four-step decisions without driving
new rover journeys. Default: mask 3 at 25%, focused plot for Map 4, Scenario 2.
