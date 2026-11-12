---
type: experiment
tags: [rovers/experiment]
method: Offline scenario-balanced least-squares probe of frozen NN features
kind: Bottleneck diagnostic
scope: 11229 existing teacher-labelled observations; no new journeys
platform: Local CPU
status: complete
outcome: Output fit can improve 11.47 percent in raw MSE; hidden and recurrent gradient training remain untested
---

# 33 - Diagnose output fitting and frozen layers

[[00 - Start here|Project home]] · [[32 - Compare nonlinear example weights and hidden activation]]

## Question

Are we stuck because the final weights have not been fitted enough, or because
the final layer cannot express the teacher's choices using its frozen features?

## Result

| Fixed-feature steering fit | Raw MSE ↓ | Mean teacher disagreement |
|---|---|---|
| Before training | 0.510965 | 27.25 degrees |
| After 100 Adam updates | 0.505604 | 27.13 degrees |
| Best least-squares fit on recorded examples | 0.447629 | 25.43 degrees |

These are copying errors on the training observations, not journey fitness or
actual errors relative to the ideal route. No simulator runs were performed,
no challenge candidate was exported, and no winner was changed.

## What the probe does

Keep the 40 saved features fixed. The steering prediction is a weighted sum of
those features plus one bias: 41 unknown coefficients. Raw squared-error fitting
is a linear least-squares problem, so we can solve it directly instead of relying
on a limited number of Adam steps. Every scenario still has total weight 1/30.

The design matrix has rank 41. The unconstrained solution's largest absolute
coefficient is 37.065, inside [-100,100],
so it also solves the version with the challenge's coefficient bounds. The code
would use a bounded solver if the unconstrained solution violated those bounds.
An independently calculated residual norm checks the reported objective.

This establishes the minimum of this raw-MSE objective on this fixed dataset
and representation, within numerical precision. It does not establish the best
possible clipped-command error, rollout fitness, or unseen-state performance.

## What it tells us

1. **Optimization is not finished:** raw MSE can decrease a further
   11.47% without changing any features.
2. **Output-only fitting remains imperfect:** even the best raw-MSE fit has
   25.43 degrees mean teacher disagreement.
   This makes feature learning worth testing, but does not prove a particular
   hidden layer is responsible or that changing it will improve journeys.
3. **Known examples are not new journeys:** steering changes the states encountered.
   Own-journey collection with the current four-step teacher remains a separate
   experiment; older own-journey work used earlier teacher/checkpoint versions.

## What has and has not been tested

| Part | Evidence so far | Remaining question |
|---|---|---|
| Final steering row | Random searches; gradient training; learning rates; longer runs | Does a better fixed-feature fit improve driving? |
| Hidden `lin4` | Random bias perturbations | Train its weights and bias with the teacher loss |
| Recurrent `recurr` | Existing weights remain frozen during imitation | Learn useful memory using sequence-aware training |
| Convolutions and earlier dense layers | Existing weights remain frozen during imitation | Learn terrain/state features relevant to steering |
| Final activation | Tanh-to-Softsign with frozen earlier weights failed | Do not confuse that one failure with every activation choice |
| Example distribution | Earlier own-journey aggregation; new four-step dataset on source journeys | Aggregate current trained-network journeys with old four-step examples |
| Masks and teacher routes | Many full-journey comparisons | Preserve evidence; not the first unexplored component |

## Proposed order (not yet executed)

1. Export and evaluate the least-squares steering fit as a cheap output-only
   control. Lower training MSE alone is not enough to promote it.
2. Keep activations and masks fixed; train `lin4` plus the steering row. That
   permits the final 40 features to change instead of merely reweighting them.
3. If extending training to recurrence, use short ordered sequences so gradients
   can account for how earlier hidden states affect later commands. Training
   against stored memory inputs alone is only a one-step approximation.

Do one controlled change at a time, evaluate actual NN journeys, and preserve
the 3.087070 / 17 and 3.139301 / 19 checkpoints. No new fitting experiment or
hidden-layer training was performed by this diagnostic.

## Files

- `searches/diagnostics/diagnose_steering_fit.py`: offline probe.
- `results/predictive/steering_fit_diagnostic_20261110_172433_726593Z/summary.json`: measurements and limitations.
- `fit_coefficients.npz`: diagnostic coefficients and predictions, not a rover chromosome.
- [[steering_fit_diagnostic.json|Portable diagnostic summary]].
