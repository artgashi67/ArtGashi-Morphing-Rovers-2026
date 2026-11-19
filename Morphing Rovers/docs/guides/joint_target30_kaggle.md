# Joint masks and CNN steering: target 30 samples

This is the larger follow-up to local mask/state/steering adaptation. The target
is a saved native rover with **30/30 collections and mean fitness <=2.10**.
The run stops when that target is independently verified; lower fitness with
all 30 is accepted. It may also complete its budget without meeting the target.

## Upload and start

1. Upload `kaggle/packages/rover_joint_target30.zip` as a Kaggle Dataset, for
   example **rover-joint-target30**, and attach it to a notebook.
2. Import `docs/kaggle/kaggle_joint_target30.ipynb`, or paste the Python from
   `docs/kaggle/kaggle_joint_target30_cell.py` into a code cell.
3. Choose CPU. The current runner keeps both training and simulation on CPU.
4. Use **Save Version → Save & Run All** for the background run.
5. Download **joint_rover_results.zip** from the completed outputs.

The launcher handles either the ZIP or Kaggle's extracted Dataset. It verifies
the exact package manifest, copies the project into the writable working folder,
and keeps existing results for resumption. A result ZIP is also created if the
subprocess fails after writing output, preserving completed checkpoints.

## What runs

The same initial neural weights are paired with original masks and two
deadline-fitted mask sets. The latter are from 100 and 300 mask-optimizer steps.
The previous verified joint-training references are retained and measured fresh
in Kaggle's runtime, rather than assuming their local scores transfer.

Each of the three arms:

- Records fresh native journeys and teacher advice under its own current forms.
  The teacher labels; the network drives.
- Learns the second convolution plus state, recurrent and steering parameters:
  **7,385 trainable values**. The first convolution, lin2, morph-request output
  row and activation choices stay fixed.
- Uses identical seeded case/start-fraction batches, 16-step windows, eight
  streams and Adam at 0.0001.
- Exports checkpoints at **100, 300 and 500 additional updates**, each driving
  all 30 complete native scenarios without teacher overrides.

Images are reconstructed from each recorded position on the runtime's actual
heightmaps. This avoids uploading hundreds of megabytes of terrain views.
The original-mask reference observation pass is reused as the control data.

Collection count takes priority; fitness breaks ties. A separate fitness leader
is retained. Selected files undergo independent all-30 save/load confirmations.
If the target is reached, the public `udp.fitness` entry point checks it as well.
Every checkpoint remains available; the latest is not automatically selected.
These are the 30 known challenge cases, not unseen-map validation.

## Checks and resumption

Local package checks run two real CNN optimizer updates for all three forms,
verify image reconstruction against recorded native features, finite nonzero
conv2 gradients, intended parameter scope, and exact exported predictions.
They make no claim about new mission performance.

The background run checks package/input hashes and runtime identity. Completed
scenario observations and evaluations are reused. Training currently replays the
deterministic schedule from its initial weights; saved exports must match before
cached scores are accepted. Training/Adam states are also retained for inspection.
Do not describe this as continuing Adam directly from the last saved update.

The run has three training arms and up to nine full checkpoint evaluations,
plus fresh references, labelled observations and winner confirmations. Allow a
background compute session; its duration depends on the runtime. It stops early
if the native completion target is met.

Results include `summary.json`, separate best collection/fitness `.npy` files,
all per-case scores/routes, example data and optimizer checkpoints.
