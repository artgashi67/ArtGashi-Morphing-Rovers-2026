---
type: concept
tags: [rovers/concept, algorithms]
---

# Algorithms in this project

[[00 - Start here|Project home]] · [[Predictive steering]] · [[Imitation learning and loss]]

An algorithm is a procedure for turning inputs into a result. Our project has
several procedures working together; the neural-network architecture is only
one part of the system.

| Part | Inputs | Procedure | Result |
|---|---|---|---|
| Rover controller | Terrain, current rover state, previous memory | Run the network's layers | Steering command, morph request, updated memory |
| Predictive teacher | Position relative to sample, heading, speed and terrain | Predict movement and compare possible turns | Suggested steering command |
| Optimization | Candidate parameters and examples or mission scores | Random search, differential evolution, or gradient-based learning | New candidate parameters |
| Evaluation | Saved candidate and scenario definitions | Reset the rover, simulate each journey, aggregate outcomes | Fitness, collections, routes and runtime |

## What makes this algorithmic work?

We choose a decision procedure, implement it precisely, and test its behaviour.
For example, aiming at the sample's current bearing and aiming after predicting
the rover's next movement are different control algorithms. Searching candidate
turns several steps ahead is another decision procedure.

The quality of the algorithm depends on its assumptions and tradeoffs: steering
delay, limited turn rate, terrain speed, limited view, memory and computation.
A method can make a better immediate turn yet lead to a slower complete journey.

Training is also an algorithm. A loss defines what errors count; backpropagation
calculates derivatives; Adam uses them to update parameters. Choosing a loss,
data distribution, update budget and memory treatment affects the learned policy.
Using Adam does not remove the engineering decisions around it.

## Our sequence-training question

Earlier lin4 training supplied the original rover's recorded memory independently
at every step. Sequence training instead passes the current network's generated
memory into its next step. Errors can propagate backward through 16 steps before
the computation graph is detached; the memory's numerical value continues into
the next block. Cases reset separately.

The trainable scope is still 1,681 parameters: lin4 weights and biases plus the
steering output row. Recurrent weights stay fixed, but gradients can pass through
the recurrence to earlier hidden computations.

Training still follows recorded sensor observations and teacher labels. It does
not differentiate through the physics or invent new positions. Actual complete
journeys are a separate evaluation with the saved network in control.

## How to present the contribution

Explain the problem, the algorithm, the reason for its design, its computational
cost, and the measured tradeoffs. Keep teacher-driving results separate from
exported-network results. Show failed approaches when they explain a design
decision, rather than listing every parameter trial.

Our strongest evidence comes from matched comparisons and saved rover journeys.
Lower training loss alone is not a successful control algorithm. All current
comparisons use known challenge scenarios, so they do not establish performance
on unseen maps. Course-specific requirements still determine what must appear in
the final submission.
