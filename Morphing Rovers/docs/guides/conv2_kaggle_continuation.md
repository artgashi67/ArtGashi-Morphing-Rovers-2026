# Continue conv2 training on Kaggle

Upload `kaggle/packages/rover_conv2_300_to_1000.zip` as a Kaggle Dataset.
Suggested dataset name: **rover-conv2-continuation**.

Create a notebook named **Conv2 Training Continuation** and attach that Dataset.
Import `docs/kaggle/kaggle_conv2_continuation.ipynb`, or paste the contents of
`docs/kaggle/kaggle_conv2_continuation_cell.py` into one code cell.

Choose **CPU / no accelerator**, then **Save Version → Save & Run All** to run
in the background. This workflow is documented in
[Kaggle's notebook guide](https://www.kaggle.com/docs/notebooks).
The launcher supports a ZIP upload and an automatically extracted Dataset.
No credentials are included in the package.

## What the experiment does

Both arms start from their own saved **300-update model and Adam state**.
The control keeps both convolutions frozen. The other arm learns `conv2` in
addition to the same state, memory and steering layers. Masks, first convolution,
lin2, morph-output row, pooling and activations stay fixed.

Checkpoints: **500, 750 and 1,000 total updates**. These are 200, 450 and 700
additional updates. Learning rate remains **0.0001**. The original seeded batch
schedule continues at batch 301. The same saved old/own-journey examples and
teacher labels are used; there is no new teacher collection.

The small upload contains maps, recorded positions and an exact float32 lookup
table instead of hundreds of megabytes of repeated terrain views. The runner
reconstructs the images and checks their complete hashes against the original
training arrays. This preserves every training pixel exactly.

Kaggle's libraries can differ from the local environment. The runner verifies
the package and saved states, then freshly evaluates the original 27-collection
reference and both 300-update starting models. Local history is retained for
context and excluded from selection. Every new checkpoint drives all 30 complete
native scenarios. Selected winners receive independent save/load repeats.

There are **270 reference/new-checkpoint journeys** and at most **60 winner
confirmation journeys**. Runtime depends on the Kaggle environment.

## Results and recovery

Outputs are written to `/kaggle/working/conv2_300_to_1000/` and a sibling ZIP.
Download **conv2_300_to_1000.zip** when the notebook finishes.

- `summary.json`, `comparison.csv`: fitness and collection comparisons.
- `conv2_kaggle_comparison.png`: fitness and collection plots after completion.
- `best_fitness_candidate.npy`, `best_collection_candidate.npy`: selected rovers.
- `best_fitness.json`, `best_collection.json`: identities and confirmation status.
- `references/`: fresh starting-rover evaluations.
- `cnn/`: every saved model, Adam state, score table and recorded route.
- `confirmations/`: independently repeated selected routes.

The best files are updated after each complete candidate evaluation, so a later
regression cannot replace a better completed result. Checkpoints are retained.
Every 50 updates, a rolling model/Adam state is saved as well.

Rerunning the same cell in the same environment resumes from these files.
Completed scenario evaluations are reused. A fresh Save & Run All job may start
with an empty working directory; continuing after a separate job needs its
downloaded results attached and copied into the expected output directory.
The result ZIP alone is not the training input package.

Do not compare a Kaggle number directly with 2.307824 without also comparing its
fresh 300-update reference score. The 30 scenarios are optimization cases;
this run does not establish performance on unseen maps.
