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

## Learning a planning teacher
A road planner can choose waypoints and turn them into a recommended steering
command. That command becomes the target for one training example; the road
itself is not added as another controller input.

For example, network prediction `+0.2` and teacher target `-0.5` give squared
error `0.49`. Backpropagation computes gradients of that error through the
network, and Adam updates its parameters. The teacher is removed when evaluating
the student driving by itself.

Early experiments trained only 40 steering weights and one bias, leaving
the preceding features fixed. Later lin4 training changed the last hidden layer
as well. [[51 - Learn the state representation and recurrent weights]] also
trains the state-processing and recurrent weights: 5,321 trainable values total.
That lets the representation change while the terrain branch stays fixed.

Improving the teacher and learning its behavior remain distinct experiments.
For a stateful waypoint teacher, reset its route plan for each journey when
collecting labels. Training loss is still checked against actual driving.

## Explain it yourself
> [!question]- Does backward change the weights?
> It calculates gradients. The optimizer's step changes the weights.
