---
type: "experiment"
tags: ["rovers/experiment"]
method: "Supervised output-layer training"
kind: "Learning experiment"
scope: "Map 4, Scenario 5"
platform: "Local"
status: "completed"
outcome: "Lower copying error; worse journey"
---

# 08 - Single-scenario imitation

[[00 - Start here|Project home]] · [[Experiment register.base|Experiment table]]


## Question
Can the output layer learn [[Predictive steering]] from examples recorded during
the baseline's journey?

## Setup
- Training journey: Map 4, Scenario 5.
- Recorded examples: 399.
- Fixed feature vector: 40 values per example.
- Train steering: 40 output weights and 1 output bias.
- Adam, learning rate 0.001, 100 epochs.
- Earlier layers and masks remain fixed.

## Results
| Measure | Before training | After training |
|---|---:|---:|
| Command MSE on recorded examples | 0.768596 | 0.339013 |
| Command MAE on recorded examples | 0.790524 | 0.457187 |
| Mean turn difference from teacher | 35.57 degrees | 20.57 degrees |
| Actual scenario fitness | 17.649740 | 37.242329 |
| Sample collected on fresh journey | Yes | No |

> [!important] What this teaches us
> Copying the teacher more closely on saved examples did not improve this
> fresh journey. Training error and mission performance measure different things.

## Explanation to investigate
Once the student turns differently, it visits different positions and gets new
inputs. Its saved examples came from the baseline's positions. This is a
plausible explanation, not a cause established by this experiment. The fixed
features and remaining imitation error may also matter.

Read [[Imitation learning and loss]] and [[Training on the students own journeys]].

## Code
`searches/predictive/train_predictive_output_layer.py`

**Next:** [[09 - Predictive teacher validation]].
