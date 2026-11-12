---
type: experiment
tags: [rovers/experiment]
method: Refine total pre-Sigmoid scale around 0.95; preserve selected working reference
kind: Actual saved-network journeys; no training
scope: 60 new journeys with previous scale results reused
platform: Local CPU
status: complete
outcome: Neither 0.925 nor 0.975 improves the selected 0.95 working rover
---

# 42 - Continue from the scale 0.95 working rover

[[00 - Start here|Project home]] · [[41 - Test nearby scales around 0.9]]

## Working reference

Choose the **scale-0.95 rover** as the starting point for continued optimization:
**3.099549 fitness and 20/30 collections**. Save a named, exact copy at
`baselines/baseline_sigmoid_0_95.npy`. The adjacent JSON records its fingerprint,
file hash, source, scores, routes and library/source identity.

New experiments can import `WORKING_BASELINE` from `searches/_paths.py` and load
that file. It already contains the scaling: multiplying it by 0.95 again would
produce a different rover. Historical experiments keep their fixed references.
Selecting a working reference does not change the best-fitness or best-collection
records. The original **3.087070 / 17** and scale-0.9 **3.159890 / 21** remain saved.

## One small refinement

Test **0.925 and 0.975 total scales**, independently relative to the original
pre-scaling candidate, and compare with 0.95. Only lin2.weight, lin3.weight and
lin3.bias change. No fitting, masks, activation codes or teacher override.

| Total scale | Mean fitness (lower is better) | Collections | Evaluation |
|---|---|---|---|
| **0.95 working reference** | **3.099549** | **20/30** | Reused |
| 0.925 | 3.223606 | 16/30 | 30 new journeys |
| 0.975 | 4.424585 | 18/30 | 30 new journeys |

Both neighbours are worse on both metrics, so keep the selected 0.95 working
rover. This does not establish an optimal scale: the journey score is sensitive
to small changes and includes discrete outcomes. In Map 4 Scenario 5, for
example, scale 0.975 scores **38.203426**, compared with **2.084266** at 0.95.
That identifies an outcome change; its cause has not been diagnosed here.

## Decision

Use 0.95 for subsequent experiments. Further tiny scale searches have not yet
been justified by these results. A useful next investigation would inspect one
of its ten remaining failed scenarios and choose a change based on that path.
No such diagnostic or training has run in this experiment.

## Verification and files

Both saved/reloaded trial networks drove all 30 cases using their own memory.
Scope, bounds, exact chromosome round trips and native-forward checks passed.
All 60 route-derived scores and collection flags match; maximum score discrepancy
is below 0.0000007. All four earlier scale sweeps were verified and reused,
including inherited result folders; none of those journeys was repeated.

These remain evaluations on the 30 known scenarios, not unseen-map validation.

- Runner: `searches/predictive/test_merged_sigmoid_scales.py`.
- Arguments: `--scales 0.925 0.975 --reuse results/predictive/merged_sigmoid_scales_20261111_174948_211437Z`
  (use the complete project-relative path when launching from the workspace).
- Run: `results/predictive/merged_sigmoid_scales_20261111_180108_205738Z/`.
- `comparison_to_working.csv` compares every new case directly with 0.95.
- Baseline: `baselines/baseline_sigmoid_0_95.npy` and matching `.json`.
- [[sigmoid_refinement_summary.json|Full comparison]] · [[sigmoid_refinement_verification.json|Checks and ten remaining failed cases]].

![[sigmoid_refinement.png]]
