---
type: experiment
tags: [rovers/experiment]
method: Native-route coordinate mask search and smaller edit checks
platform: Local CPU
status: complete
outcome: No improvement; retain 2.300927 fitness and 28 collections
---

# 57 - Refine masks on the 28-sample network

[[00 - Start here|Project home]] · [[56 - Continue conv2 on Kaggle]] · [[29 - Protect coverage while changing individual mask cells]]

## Question

Can small changes to the four rover forms improve the new 500-update saved NN?
Old mask experiments used earlier controllers or teacher routes. This experiment
records the **current 28-sample native network**, with no steering replacement.

## Results and decision

| Candidate | Mean fitness ↓ | Collected |
|---|---:|---:|
| Current rover | 2.300927075 | 28/30 |
| Mask 2: full edit | 2.339178363 | 28/30 |
| Mask 3: full edit | 2.302898538 | 27/30 |
| Mask 3: quarter edit | 2.321053966 | 28/30 |
| Mask 3: half edit | 2.328685280 | 26/30 |

**Keep the current masks and NN.** None of these four candidates improves mean
fitness. Full mask-3 editing loses Map 6 scenario 5; smaller changes do not rescue
the proposal overall. This is a bounded result, not proof that masks cannot improve.

## How the code works

1. Load `baselines/best_conv2_kaggle_2_300927.npy` and check its hash and runtime.
2. Observe the exact 11×11 patch used in every native movement. Record all four
   speed factors and the active form **before morphing**. The observed baseline's
   complete routes and scores must reproduce the previously verified ones exactly.
3. Give each known scenario equal weight. Scenarios 1–3 guide the small cell
   search; scenarios 4–5 screen final proposals. This is not unseen-map testing.
4. Independently search each mask's 120 non-centre cells, trying ±0.02 then ±0.005.
   Reward best-of-four coverage, emphasize patches where all forms are slow, and
   penalize damage to useful existing matches. Apply the earlier coverage guards.
5. Verify proposals using the simulator's speed function. Masks 0/1 stay unchanged
   under this objective, so skip duplicate journeys. Mask 2 changes 117 cells;
   mask 3 changes 109. Maximum individual edit: about 0.025.
6. Drive both eligible saved candidates on all 30 cases. Then test a quarter and
   a half of the mask-3 **cell differences**, each from a fresh baseline copy.

All NN weights, biases, activation choices and mask centre values remain fixed.
We reuse the earlier search mathematics; the observations and proposals are new.
Terrain screening alone never selects a mission winner.

## What the diagnostics show

All four masks are used: approximately **23.2%, 24.2%, 24.7%, 27.9%** of movements
for modes 0–3. No form is unused. Mask 2 has the largest average loss of available
best speed when removed. Usage frequency alone does not measure unique value.

On the two failures, even the best available form is below half speed on **49.8%**
and **46.4%** of recorded steps. Mean active speed factors are **0.430** and **0.455**.
Mean best-of-four factors are **0.537** and **0.563**; cooldown and existing switching
logic contribute to the active/best gap. These fixed-position comparisons do not
establish what a new route would achieve.

| Failed case | Closest distance | Movement steps | Net progress / path travelled |
|---|---:|---:|---:|
| Map 2, scenario 1 | 1154.0 | 500 | 98.1% |
| Map 3, scenario 3 | 1014.0 | 500 | 98.7% |

The two failures exhaust 500 steps while still far from the sample. They do not
circle near it in these recordings. Substantial speed/route improvement is needed
to close that remaining distance; a near-target steering fix would miss this issue.

Small mask edits also alter speed inputs, future positions, terrain observations,
mode choices and recurrent state. That explains why better fixed-patch matching
can still produce worse whole journeys with unchanged neural weights.

## Evidence and files

Runner: `searches/masks/refine_native_journey_masks.py`.

```powershell
.\.venv\Scripts\python.exe "Morphing Rovers/searches/masks/refine_native_journey_masks.py"
```

The runner records, screens and evaluates. `--reuse-screen FIRST_RUN_FOLDER`
tests the two smaller mask-3 edits using the existing verified observations.
`--resume RUN_FOLDER` reuses completed work with identical source/settings/runtime.

Original protected candidates are unchanged. **150 new native journeys**:
30 observed baseline + 4 candidates × 30. No teacher runs and no training.
Compute time: **2.79 minutes**. Torch **2.14.1+cpu**,
NumPy **2.5.4**. Every evaluated route passes independent
fitness and collection-flag reconstruction checks.

Results:
- `results/masks/native_journey_masks_20261117_152905_198543Z`
- `results/masks/native_journey_masks_20261117_153142_667037Z`

[[native_mask_results.json|Combined results and diagnostics]]

![[native_mask_comparison.png]]
