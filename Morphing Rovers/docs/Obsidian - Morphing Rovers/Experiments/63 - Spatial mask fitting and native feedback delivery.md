---
type: experiment
tags: [rovers/experiment, rovers/algorithms, rovers/milestone]
method: spatial inverse-speed mask fitting and native proportional feedback
platform: Local CPU; final Differential Evolution prepared for Kaggle
status: local-complete-cloud-pending
outcome: 2.138799 / 28; target unmet
---

# 63 - Spatial mask fitting and native feedback delivery

[[00 - Start here|Project home]] · [[62 - Differential Evolution versus random mask search]]

> [!important] Verified result
> **28/30 samples, mean native fitness 2.138799226284027.**
> Independently rerunning the saved chromosome reproduces all scores and routes.
> The target of **30/30 and <=2.10 remains open**.

## What changed

We stopped assuming that a better average speed on a recording must mean a
faster completed journey. Slow terrain contributes many recorded time steps,
and failed recordings do not include the rest of the road to the sample.

Instead, build complete straight spatial routes from start to sample, sampling
terrain every two pixels. Estimate travel time as distance divided by speed.
Replay the native cooldown and old-form movement delay, then fit the four masks
with Adam. The route model is an approximation; full native journeys decide.

We also encoded a simple controller inside the existing NN:

```text
z = signed angle error / pi
steering = clip(4*z - 0.03, -1, 1)
mode request = +1
```

The NN weights implement this rule through Hardtanh pass-through channels.
Terrain still controls mask matching and movement speed. This selected steering
rule does not use the CNN features or recurrent memory; their contributions are
zero. It remains a valid native 19,133-number rover chromosome. There is no
external teacher in the saved candidate.

## Native results

| Candidate | Collected | Fitness |
|---|---:|---:|
| Previous selected rover | 28 | 2.182007595 |
| Fitted masks, 50 updates, learned NN | 26 | 2.204605126 |
| Fitted masks, 150 updates, learned NN | 28 | 2.175479277 |
| Fitted masks, 300 updates, learned NN | 27 | 2.196071382 |
| Fitted masks, 150 updates, native feedback | **28** | **2.138799226** |

The final spatial study took about **3 minutes**, with a five-minute runtime
deadline. No local 20-minute experiment was started. Earlier short steering
pilots are controls, not extra successful samples.

![[final_native_trajectories.png]]

![[final_native_masks.png]]

## What still fails

Map 2 / Scenario 1 and Map 3 / Scenario 3 both use all 500 movements and remain
in bounds. Final distances are about **1,372** and **826 pixels**, respectively.
They need better progress over the terrain; these two failures are not small
loops around a nearly reached sample. This does not prove that the target is
impossible.

## Next large computation

The prepared Kaggle campaign runs **DE/rand/1/bin** on actual all-30 missions,
using two sources: the selected feedback rover and the learned NN with the same
fitted masks. It changes four mask scales, four mask blends, steering output gain
and bias, and a morph bias threshold for the learned NN only. The feedback
source keeps its always-request policy and has ten active coordinates.

Selection first maximizes collections, then minimizes mean native fitness.
Each source gets up to 108 objective calls, plus independent leader repeats.
That is cloud work, not a local test. **Prepared is not run**: no cloud result is
claimed in this note.

## Clean project and explanations

The runnable delivery is `Morphing Rovers/solution/`. The selected binary rover,
its JSON record, both score tables, both route recordings, and figures are in
`solution/artifacts/`. Existing research and historical candidates are preserved.

- [[Final project explained]] — ideas, formulas, simulator and algorithms.
- [[Final function reference]] — the purpose and behavior of each new function.
- [[Final results and limits]] — measured evidence and remaining work.

> [!tip] Stopping and resuming
> Stop answering ends the agent's response. A later continuation uses saved
> files and conversation context. Search checkpoints separately preserve the
> DE population, random state and pending trial. A compatible Kaggle run can
> resume them; it does not automatically resume merely because a chat resumes.
