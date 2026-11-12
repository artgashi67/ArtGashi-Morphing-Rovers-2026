---
type: experiment
tags: [rovers/experiment]
method: Independent pre-Sigmoid scales 0.85 and 0.95 from the fixed source NN
kind: Actual saved-network journeys; no training
scope: 60 new scenario evaluations; verified earlier results reused
platform: Local CPU
status: complete
outcome: Scale 0.95 reaches 3.099549 and 20 collections; original fitness and scale-0.9 collection winners retained
---

# 41 - Test nearby scales around 0.9

[[00 - Start here|Project home]] · [[40 - Test scales before the merged Sigmoid]]

## What changed

Test **0.85 and 0.95**, each applied directly to the original 3.087070 / 17
candidate. Multiply `lin2.weight`, `lin3.weight` and `lin3.bias` by that factor.
This changes the terrain/state sum entering Sigmoid to approximately
`sigmoid(scale * combined)`, with ordinary float32 rounding.

These are independent experiments: scaling the 0.9 candidate by 0.95 would
produce 0.855 of the original, a different experiment. Masks, activation codes,
lin4, recurrence and output weights remain fixed. No training or teacher override.

## Results

| Candidate | Mean fitness (lower is better) | Collections | Evaluations |
|---|---|---|---|
| Original, scale 1 | **3.087070** | 17/30 | Reused |
| Previous trained alternative | 3.139301 | 19/30 | Reused |
| Scale 0.9 | 3.159890 | **21/30** | Reused |
| Scale 0.5 | 3.898870 | 18/30 | Reused |
| Scale 0.85 | 3.361858 | 15/30 | 30 new |
| Scale 0.95 | **3.099549** | **20/30** | 30 new |

The new 0.95 candidate collects three more samples than the original with only
**0.404% higher fitness**. It also beats the previous 19-collection alternative
on both metrics: lower fitness and one extra collection. Scale 0.9 still wins
on collection count; the original still wins on challenge fitness.

Against the original, scale 0.95 improves 15 case scores and
worsens 15. Collections gained (map, scenario):
**[(1, 2), (1, 4), (3, 4), (5, 4), (6, 4)]**. Collections lost: **[(1, 1), (3, 1)]**.

The known-case choices now include:

- **3.087070 / 17:** lowest challenge fitness.
- **3.099549 / 20:** useful compromise, close fitness with more collections.
- **3.159890 / 21:** highest collection count among these saved networks.

Scale 0.85 is worse on both measures and does not replace any checkpoint.
Keep earlier candidates as history; the three choices above involve a tradeoff,
so none should be described as best on both metrics.

## What we learned

On the same ten selected diagnostic observations, low-slope Sigmoid units are
58% at scale 1, 56.25% at 0.95, 54.25% at 0.9 and 53% at 0.85. Less saturation
does not mean steadily better driving. These are ten selected observations,
not a representative saturation estimate for all journeys.

Actual journeys include changing terrain, modes, memory and discrete decisions.
The tested scores do not show a smooth curve, and two nearby measurements do
not establish an optimal scale. This is performance on the 30 known scenarios,
not unseen-map validation. No further sweep or retraining has run.

## Checks and files

- Finite in-bounds candidates; only the three intended parameter tensors change.
- Exact chromosome round trip; masks and activation codes unchanged.
- Unit scale preserves the source candidate and saved features exactly.
- Fixed-observation forwards match native controller calls. Maximum pre-Sigmoid
  scaling discrepancy is 0.000004769, consistent with float32 rounding.
- Both new saved/reloaded networks drove all 30 scenarios with their own memory.
- All 60 new route-derived scores and collection flags match the evaluator;
  maximum score discrepancy is below 0.0000006.
- Earlier scale candidates were reconstructed from source and matched by exact
  values/fingerprint. Source and library identities, complete scores and saved
  routes were checked before reuse. No old journeys were rerun.
- Run: `results/predictive/merged_sigmoid_scales_20261111_174948_211437Z/`.
- New compromise: `scale_0.95/candidate.npy`.
- `best_candidate.npy` and `best_collection_candidate.npy` preserve the original
  and scale-0.9 winners, respectively; their original files remain untouched.
- [[sigmoid_neighbour_scales_summary.json|Full results]] · [[sigmoid_neighbour_scales_verification.json|Verification]].

Use the same script with explicit arguments:

```powershell
.\.venv\Scripts\python.exe "Morphing Rovers/searches/predictive/test_merged_sigmoid_scales.py" --scales 0.85 0.95 --reuse "Morphing Rovers/results/predictive/merged_sigmoid_scales_20261111_172834_700308Z"
```

The completed run is already saved. To resume an interrupted run, keep those
same `--scales` and `--reuse` arguments and add `--resume FOLDER`.

![[sigmoid_neighbour_scales.png]]
