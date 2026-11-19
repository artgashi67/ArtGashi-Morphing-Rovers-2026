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
The historical **3.087070 / 17** and scale-0.9 **3.159890 / 21** checkpoints remain
separate choices. Historical experiment scripts retain their fixed references.
The older `baseline_6_649377.npy` is retained for reproducible early experiments.

## Direct mission-fitness pilot, 16 November 2026

The immutable working reference above is unchanged. Fitness choice at completion of that pilot:
**3.087069770 / 17**, `results/masks/mask_coverage_20261106_133215_245804Z/best_network_candidate.npy`. Current collection
choice: **3.159890346 / 21**, `results/predictive/merged_sigmoid_scales_20261111_172834_700308Z/best_collection_candidate.npy`.
See Obsidian experiment 50 and `results/predictive/steering_mission_de_20261116_140632_523635Z/search/report.json`
for the completed fixed-budget search and independent saved-winner checks.

## Verified state-and-memory fitness record, 16 November 2026

`best_state_memory_3_038392.npy` is a protected copy of the new best tested
native-NN candidate: mean scenario fitness **3.038391622**, **20/30 collections**.
Independent `udp.fitness` returns **3.038391352** and reproduces all 30 paths
and per-case scores exactly; the tiny aggregate difference is floating-point
accumulation. Adjacent JSON records the candidate/file hashes and provenance.

This preserves `WORKING_BASELINE` and all earlier candidates. It does not change
historical experiment inputs or the separate 21-collection record. See Obsidian
experiment 51 and `results/predictive/state_memory_steering_20261116_152242_505226Z/`.

## State/memory expansion, 16 November 2026

Best retained fitness: **2.330892 / 25**, `baselines/best_state_memory_2_330892.npy`.
Collection alternative: **2.331062 / 27**.
The final round lowers fitness by only 0.0073% and loses 2 collections. Preserve both records and prefer 2.331062 / 27 as the practical choice. Stop this continuation/mixture recipe here. This stopping decision follows the observed tradeoff; it does not establish a limit for other training methods.
See Obsidian experiment 52. Existing protected files and WORKING_BASELINE remain intact.

## Matched terrain projection test, 16 November 2026

Learning lin2 does not beat the best matched control in this budget. Keep the separately selected fitness and collection choices.
Fitness choice: **2.330892 / 25**, `baselines/best_state_memory_2_330892.npy`.
Collection choice: **2.331062 / 27**, `baselines/best_state_memory_2_331062.npy`.
Existing baselines are preserved; WORKING_BASELINE is unchanged. See experiment 53.

## CNN and morph-request pilot, 16 November 2026

learn_conv2_100 establishes a verified fitness record of 2.314890 / 26. Keep 2.331062 / 27 as the collection choice; the three tested morph gates worsen missions.
Fitness: **2.314890 / 26**; collection choice: **2.331062 / 27**.
See Obsidian experiment 54. Working reference and earlier protected files are unchanged.

## Conv2 continuation, 16 November 2026

learn_conv2_300 improves the verified fitness record to 2.307824 / 27. Collection choice: 2.307824 / 27.
Fitness candidate: `baselines/best_conv2_continued_2_307824.npy`.
Collection candidate: `baselines/best_conv2_continued_2_307824.npy`.
See experiment 55. Earlier protected files and WORKING_BASELINE remain unchanged.

## Kaggle-trained conv2 winner, 17 November 2026

`best_conv2_kaggle_2_300927.npy` is the verified fitness and collection choice:
local **2.300927075 / 28**, Kaggle **2.301502252 / 28**.
All 30 local routes and per-case scores repeat exactly. It recovers Map 6
Scenario 5 without losing earlier collections. Adjacent JSON records provenance
and both environments. Earlier baselines and WORKING_BASELINE are preserved.

## Joint forms and steering, 18 November 2026

Preferred collection record: **2.184913 / 28**, `best_deadline_28_2_184913.npy`.
Separate fitness record: **2.138032 / 27**, `best_deadline_27_2_138032.npy`.
Both change forms while retaining the original 28-sample NN weights, and both
have exact independent full-route/score confirmations. The matched joint
mask/steering records `best_joint_28_2_185920.npy` and
`best_joint_27_2_159913.npy` are independently confirmed and retained too.
Adjacent JSON supplies hashes and provenance. Earlier files and WORKING_BASELINE
are preserved. Completion requires native 30/30 and <=2.10; not yet achieved.
See Obsidian experiment 60. Larger joint conv2 training is prepared for Kaggle.
