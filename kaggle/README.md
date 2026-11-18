# Kaggle files

- `packages/`: self-contained ZIPs to upload as Kaggle datasets.
- `archive/`: an older extracted package and its smoke-test results, preserved
  for reference rather than mixed with upload files.

Notebooks and pasteable cells live in `Morphing Rovers/docs/kaggle/`.
The ZIPs retain their original internal structure and experiment settings.
Updated notebook launchers find entry scripts by filename, so they work with
these snapshots as well as the reorganized source tree.

The current individual-mask continuation uses `packages/rover_all_mask_blends.zip`.
Upload it as dataset `rover-all-mask-blends`, then open
`Morphing Rovers/docs/kaggle/kaggle_all_mask_blends.ipynb` (or paste its companion
`kaggle_all_mask_blends_cell.py`). Choose CPU and Save Version → Save & Run All.
Eleven completed full sweeps and three partial scenarios are included; 387
scenario simulations remain. Different-library history is retained but excluded
from winner selection. If no included baseline matches the runtime versions,
the runner evaluates a fresh baseline control. Outputs include a score heatmap,
per-scenario checkpoints, candidates, routes, provenance, and a downloadable ZIP.

Checkpoint-loader repair: the updated all-mask cell also repairs the initial
uploaded package in its writable working copy. JSON-loaded routes are merged
into `Record`'s default-list dictionaries, so untouched scenarios can record
their first coordinates. Existing saved scenarios are preserved; a dataset
re-upload is not required when using the updated cell.

Conv2 continuation: upload `packages/rover_conv2_300_to_1000.zip` as Dataset
`rover-conv2-continuation`, then import
`Morphing Rovers/docs/kaggle/kaggle_conv2_continuation.ipynb`.
CPU; Save Version > Save & Run All. Saved Adam states continue from 300 to
500/750/1000 updates. Package checks pass locally; Kaggle results pending.

The 300-to-1000 conv2 continuation completed on 17 November 2026.
500 updates wins: Kaggle 2.301502 / 28; locally 2.300927 / 28
with exact independent confirmation. See completed experiment 56.
