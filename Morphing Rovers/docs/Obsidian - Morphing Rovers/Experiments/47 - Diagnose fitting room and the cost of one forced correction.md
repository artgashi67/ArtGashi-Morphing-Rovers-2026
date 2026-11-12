---
type: experiment
tags: [rovers/experiment]
method: Exact weighted linear least squares and one equality-constrained fit on saved features
kind: Offline fitting diagnostic; no rover journeys or exports
scope: The same 11,192 examples and both weighting schemes from experiment 46
platform: Local CPU
status: complete
outcome: Lower average fitting error remains possible, but its optima miss the approach target; forcing it raises loss 15-16 percent and shifts many other predictions
---

# 47 - Diagnose fitting room and the cost of one forced correction

[[00 - Start here|Project home]] · [[46 - Compare ordinary and stronger approach weighting]] · [[33 - Diagnose output fitting and frozen layers]]

## Question

Did the 100-update steering fits fail because they were not fitted enough, or
because the current fixed features and average-loss objectives favour different
predictions? Reuse the same dataset to calculate exact solutions before training
more layers.

The output is linear in **40 saved features plus one bias**. For each of the two
saved weighting schemes, solve weighted raw-steering least squares directly.
Then solve again with one extra equality: the raw command at the verified
movement-395 observation must equal **-0.92800474**, or **-41.76021 degrees**.

## Exact fits without the equality

| Objective | Raw MSE after Adam 100 | Best fixed-feature raw MSE | Reduction | Turn at approach observation |
|---|---|---|---|---|
| Ordinary | 0.483514 | **0.431759** | 10.70% | **+0.816°** |
| Near x3 | 0.480243 | **0.428615** | 10.75% | **-2.594°** |

Each row uses its own saved objective weights. The MSE values across the two
rows should not be treated as the same objective. The successful approach target
is **-41.760°**. Thus more optimization could lower average fitting error, but
the exact optima still miss this particular correction. In the weighted case,
the approach prediction is almost the same as after the 100 Adam updates.

On common reporting weights, the exact ordinary and weighted fits have overall
turn MAE **24.976°** and **24.880°**, versus about 26.67° after Adam. Their near
MAE values are **27.669°** and **24.088°**. Better aggregate fit does not require
the critical observation to become correct.

## Enforce the successful approach command

| Objective | Raw MSE with target enforced | Increase over its minimum | Other-example mean absolute turn shift | Change in other-example turn MAE |
|---|---|---|---|---|
| Ordinary | 0.502904 | **16.48%** | **8.37°** | +1.025° |
| Near x3 | 0.493831 | **15.22%** | **7.87°** | +0.787° |

The forced approach prediction reaches **-41.760°** in both solutions. This is
feasible within the coefficient bounds: maximum absolute coefficients are
**76.71** and **73.09**, below 100. It is therefore incorrect to say the output
layer cannot produce the desired turn.

However, enforcing that turn also changes the predictions on other recorded
states. About **59.19%** and **56.48%** of the other-example objective weight
has a command shift larger than five degrees. The averages and MAE changes in
this table use the respective objective weights, excluding the forced point.
Near-example MAE improves under the constraint, while other-example MAE worsens.
This is a measurable tradeoff in the fixed representation and chosen objectives,
not a mathematical proof that the complete steering policy is unrepresentable.

## Decision

There is optimization room, but reaching the current objectives' optima would
still miss the verified correction. Simply extending those same output-only
fits would not make their final optima choose it.

The next reasonable controlled experiment is **lin4 plus the steering output**:
allow the features used for steering to change, so useful corrections may become
more selective. Keep the current dataset and starting candidate as references,
and evaluate complete journeys because lin4 also affects the recurrent state.
Our earlier lin4 test used an older candidate and data. A new test would use this
current dataset; it has **not** run here.

Other losses, regularization or constraints could also alter the tradeoff. This
diagnostic does not establish which approach will improve actual journey fitness,
nor identify lin4 as the uniquely responsible layer. No fixed-feature probe has
been deployed or promoted. Saved rover scores retain their existing records.

## Numerical verification

Both designs have rank **41**, with condition numbers about **14,871** and
**15,616**. SVD solves avoid explicitly inverting the normal matrix. All four
solutions lie within the [-100, 100] coefficient box, so the box does not bind.

Unconstrained normal-equation residuals and equality-constrained stationarity
residuals are below 0.00000001; equality errors are below 0.0000000001. An
independent null-space parameterization reproduces the constrained objectives
within roughly 0.000000000000002. With a convex quadratic objective and feasible
coefficients, these checks certify the fixed-data optima described above.

The coefficients and predictions are computed in float64. They are diagnostic
arrays, not exported rover chromosomes. Strongly correlated features and the
coefficient magnitudes also warrant care about predictions on new states.
The data are from the 30 known scenarios; no unseen-map validation is claimed.

## Files

- Runner: `searches/diagnostics/diagnose_approach_fit.py`.
- Run: `results/predictive/approach_fit_diagnostic_20261112_163311_917498Z/`.
- `linear_fit_probes.npz`: four 41-coefficient solutions, saved weights, targets
  and case IDs; no 19,133-number rover is exported.
- `fit_comparison.csv` and `summary.json`: fit metrics, other-example changes,
  hashes, bounds and numerical certificates.
- The original dataset checksum matches experiment 46; working file hash unchanged.
- [[approach_fit_diagnostic_summary.json|Full numerical results]].

![[approach_fit_diagnostic.png]]

Follow-up: [[48 - Evaluate the four exact steering fits on actual journeys]]
exports these coefficient vectors and tests their complete driving behaviour.
