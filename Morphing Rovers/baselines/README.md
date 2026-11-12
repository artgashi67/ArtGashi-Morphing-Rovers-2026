# Saved references

`baseline_sigmoid_0_95.npy` is the working reference selected for further
optimization: fitness **3.099548920**, **20/30 collections**, on the 30 known
scenarios in the recorded local environment. Its JSON stores the exact source,
candidate fingerprint, file hash, scores, routes and environment.

New experiments can load it through the shared path helper:

```python
from _paths import WORKING_BASELINE
baseline = np.load(WORKING_BASELINE, allow_pickle=False)
```

The file already contains the 0.95 scaling. Applying 0.95 again would produce
a different controller. Further changes should use independent copies.

This is a selected starting point, not the best tested challenge fitness.
The original **3.087070 / 17** and scale-0.9 **3.159890 / 21** checkpoints remain
separate choices. Historical experiment scripts retain their fixed references.
The older `baseline_6_649377.npy` is retained for reproducible early experiments.
