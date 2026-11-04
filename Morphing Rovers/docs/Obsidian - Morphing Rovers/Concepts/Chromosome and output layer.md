---
type: "concept"
tags: ["rovers/concept"]
---

# Chromosome and output layer

[[00 - Start here|Project home]]


## Design vs journey state
The candidate stores the design. Position, heading, cooldown, and recurrent
memory change during a journey. Reset starts another journey with the same design.

## The 19,133-number candidate
| Part | Count |
|---|---:|
| Four 11 × 11 rover masks | 484 |
| Network biases | 146 |
| Network weights | 18,496 |
| Two pooling choices and five activation choices | 7 |
| Total | 19,133 |

The code slices and reshapes these numbers into the required tensors.

## The output layer
It receives 40 hidden features and produces two numbers.

| Parameter | Role |
|---|---|
| `output.weight[0]`, `output.bias[0]` | Mode-switch request |
| `output.weight[1]`, `output.bias[1]` | Steering |

There are 80 weights + 2 biases. Steering alone uses 40 weights + 1 bias.
A positive mode command requests morphing; cooldown and terrain comparison
determine the actual switch.

See [[01 - Output-layer hill climbing]] and [[10 - All-scenario imitation]].

## Explain it yourself
> [!question]- Does a forward call automatically update weights?
> No. It calculates outputs and updated recurrent memory. Training requires an
> explicit parameter update.
