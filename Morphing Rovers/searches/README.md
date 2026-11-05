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
