---
type: "concept"
tags: ["rovers/concept"]
---

# Imitation learning and loss

[[00 - Start here|Project home]]


## What the student learns
An example contains 40 features entering the output layer and the teacher's
steering suggestion for that moment.

For prediction errors $e_i$:

$$
\mathrm{MSE} = \frac{1}{N}\sum_i e_i^2
\qquad
\mathrm{MAE} = \frac{1}{N}\sum_i |e_i|
$$

MSE emphasizes large errors. MAE is the mean absolute difference.
For clamped steering commands, `MAE × 45` is the mean absolute difference in
turn angle in degrees. It is not the remaining angle to the target.

## The training loop
1. `student.output(features)` calculates raw outputs.
2. `[:,1]` selects steering for every example.
3. `.mean()` combines squared errors into one loss.
4. `optimizer.zero_grad()` clears previous gradients.
5. `loss.backward()` computes gradients by backpropagation.
6. `optimizer.step()` applies Adam's parameter updates.

Training uses raw steering. Reported commands are clamped to `[-1,1]` to match
the controller's command range.

Parameter clamping to `[-100,100]` enforces a different bound: the permitted
weight and bias values.

## Saved examples vs actual journeys
`trained_commands` measures predictions on recorded examples.
A fresh journey uses the full controller to compute new commands at every step.

See [[08 - Single-scenario imitation]] for why we check both.

## Explain it yourself
> [!question]- Does backward change the weights?
> It calculates gradients. The optimizer's step changes the weights.
