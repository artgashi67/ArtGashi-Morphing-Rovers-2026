---
type: "concept"
tags: ["rovers/concept"]
---

# Predictive steering

[[00 - Start here|Project home]]


## Why predict?
The simulator moves using the current heading, then updates the heading.
Our teacher accounts for that movement before choosing a turn.

## The calculation
For current heading $\theta$ and current speed factor $v$:

$$
\text{direction} =
\begin{bmatrix}\cos\theta\\\sin\theta\end{bmatrix}
\qquad
\text{movement} = 11v\cdot\text{direction}
$$

`distance_vector = target_position - rover.position`

$$\text{remaining vector} = \text{distance vector} - \text{movement}$$

Use `atan2(remaining_y, remaining_x)` for the desired heading.
Calculate the shortest angular difference from the current heading.
Divide by $\pi/4$ (45 degrees), then clip to `[-1,1]`.

## Numbers I can check by hand
Current heading: east. Movement: `[5,0]`. Relative target: `[10,10]`.
- Remaining vector: `[5,10]`.
- Desired angle: approximately 63.4 degrees.
- Steering command: `63.4/45` clipped to `1`.

A turn beyond 45 degrees produces a full-strength turn this step. The next
step recalculates from the new situation.

## Teacher vs student
The teacher calculates suggested commands. The student is a network trained to
approximate them. The teacher uses simulator position and current speed directly;
the ability of the fixed network features to reproduce it is a separate question.

Evidence: [[09 - Predictive teacher validation]].
Training: [[Imitation learning and loss]].

## Explain it yourself
> [!question]- Which angle produces the movement vector?
> The rover's current heading, not the angle toward the target.
