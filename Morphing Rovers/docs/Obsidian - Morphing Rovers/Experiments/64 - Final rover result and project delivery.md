---
type: experiment
tags: [rovers/experiment, rovers/milestone, rovers/final]
method: native all-mission Differential Evolution
platform: Kaggle CPU
status: finalized
outcome: 2.071405 / 28; score threshold reached
---

# 64 - Final rover result and project delivery

[[00 - Start here|Project home]] ? [[63 - Spatial mask fitting and native feedback delivery]]

> [!success] Final selected score
> **Fitness 2.0714046478271486, 28/30 samples.**
> The score threshold of 2.10 is reached. The original 30-sample requirement
> remains unmet: Map 2/Scenario 1 and Map 3/Scenario 3.

The user chose to finalize the project at this result on 25 November 2026.

| Kaggle campaign | Fresh source | DE winner | Samples |
|---|---:|---:|---:|
| Feedback steering | 2.138100044 | **2.071404648** | 28 |
| Learned NN | 2.173071078 | 2.089808007 | 28 |

Each campaign completed 108 all-30 objectives, using a population of 12 and
eight generations. All 7,208 archived payload hashes were checked. Both
leaders' independent score/route repeats match exactly, covering 120 saved cases.
These are Kaggle measurements; importing them locally does not claim a new local run.

![[final_de_trajectories.png]]

![[final_de_masks.png]]

## Main things we did

- Understood the supplied chromosome, NN, rover physics and fitness.
- Built a reproducible local environment and used Kaggle for larger jobs.
- Tried parameter searches, imitation learning and own-journey examples.
- Diagnosed lost samples, limited speed and morph cooldown effects.
- Fitted mask proposals using full-route inverse-speed travel time.
- Encoded explainable feedback steering inside the allowed NN.
- Used Differential Evolution to optimize masks and steering jointly.
- Checked complete native missions, independent repeats and exact candidate identity.
- Consolidated the final source and explanations, preserving research in verified archives.

## Final files and reading order

- [[Final project explained]] ? objectives, ideas, algorithms and milestones.
- [[Final function reference]] ? brief explanations of the retained functions.
- [[Final results and limits]] ? measurements and remaining limitations.
- [[Final commands]] ? how to check, evaluate and plot the rover.

The active source is `Morphing Rovers/solution/`. The final candidate is
`solution/artifacts/best_candidate.npy`, with its score/route evidence beside it.
Reference/Your Build checkouts and retired research were removed from the live
working tree after verified backup under the workspace's `archive/`.
