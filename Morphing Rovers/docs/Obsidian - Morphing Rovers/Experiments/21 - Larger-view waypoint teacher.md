---
type: experiment
tags: [rovers/experiment]
method: Coarse visible-terrain route planning with waypoint tracking
kind: Teacher comparison
scope: All 30 scenarios
platform: Local pilot and Kaggle
status: completed
outcome: Reject waypoint teacher; retain four-step lookahead
baseline_fitness: 1.738585682710012
best_fitness: 1.738585682710012
---

# 21 - Larger-view waypoint teacher

[[00 - Start here|Project home]] · [[Experiment register.base|Experiment table]]

## Question
Can planning a longer local road through the visible terrain outperform the
four-step teacher, while reusing that road across several movement steps?

## The new teacher
Use a 9 x 9 planning grid with 8-unit spacing inside the current 89 x 89 view.
Score grid connections by approximate travel time using the predicted form's
terrain speed, plus a turning penalty. Dijkstra search includes incoming
direction. If the sample is outside the grid, choose a forward exit using an
optimistic remaining-distance cost, without querying hidden terrain.

Follow the resulting world-coordinate waypoints. Replan after six calls, a
predicted form change, route drift, substantial movement from the observation
origin, or approach to the route end. Use the four-step teacher near collection
or if planning fails. Actual movement still happens before turning.

The grid is part of the teacher, not a new neural-network layer. Graph costs
approximate movement and assume one form per plan. They do not simulate future
neural morph requests or exact curved motion. The follower may cut bends, so
the full simulation must judge the method.

## Local pilot
Same original masks and same candidate as the best four-step teacher.
Map 1, Scenario 1 only:

| Teacher | Fitness | Collected |
|---|---:|---|
| Four-step lookahead | **1.879255** | Yes |
| Larger-view waypoints | 2.016059 | Yes |

The new policy took **31.5 seconds** to evaluate, making **86 plans across 281
controller calls**. There were no planning failures. Planning less often does
not guarantee cheaper computation: each graph plan is more expensive.

This pilot was worse. The full Kaggle comparison below now confirms the overall
result for these 30 scenarios.

## Full Kaggle results

Both teachers were recomputed in the same environment with the same original
masks and input candidate. Lower fitness is better.

| Teacher | Average fitness | Collected | Computation time |
|---|---:|---:|---:|
| Four-step lookahead | **1.738586** | **28/30** | 152.3 seconds |
| Larger-view waypoints | 2.111872 | 28/30 | 888.1 seconds |

The waypoint teacher has **21.47% higher fitness**, improves **1/30** scenarios,
and worsens **29/30**. Its sole improvement is Map 2, Scenario 5:
2.284576 → 2.248693. Both policies miss Map 2, Scenario 1 and Map 3, Scenario 3.
Waypoint planning takes **5.83 times** as much computation. The entire run,
including setup and plots, takes 19.07 minutes.

Across the full run, four-step control uses 7,409 movement steps and waypoint
control uses 8,615. The new method creates 2,425 plans across those 8,615 calls:
**3.55 calls per plan on average**, even though its age limit is six calls.
Other triggers can request an earlier plan. There are **zero planning failures**;
the poor result is not explained by plans failing to exist.

## Interpretation and decision

**Retain the four-step teacher. Do not train a student on the waypoint method
as though it were an improvement.** The saved network remains 3.350656 locally,
with 19/30 collections; this comparison trained no network and changed no masks.

Using more terrain does not guarantee better commands. This version first picks
a coarse grid route using approximate edge costs, then follows that route with
a separate steering rule. The four-step method predicts movement for candidate
commands more directly. The grid assumes a fixed form, and following waypoints
can cut across bends. These are possible explanations, not isolated causes.

Map 4 shows several sharper bends in the waypoint routes. Scenario 5 worsens
from 1.064306 to 2.217304, even though both collect the sample. A useful next
diagnostic would compare predicted route cost with actual movement and speed
for one such journey before changing the planner or running a broad sweep.

This rejects this implementation and settings on the known challenge cases.
It does not establish that longer local planning cannot work.

## Verification
- Setup checks: bounded finite steering, local-view route footprint, no mutation
  of the actual rover during planning.
- All 19 packaged source/data files verified by SHA-256 and ZIP integrity.
- Package extracted and run independently on one full scenario.
- Both teachers recomputed freshly in that isolated run; pilot scores reproduced.
- Notebook and pasteable cell syntax checked.
- Returned ZIP integrity checked; both CSVs contain all 30 unique scenarios.
- Summary means, collection totals, and planner counts agree with the CSVs.
- Source candidate is identical to the local teacher reference.
- All 60 trajectories contain finite aligned arrays and obey movement/turn
  limits within floating-point tolerance.

Kaggle always recomputes the reference with `--fresh-reference` to avoid comparing
its teacher score directly with a different Windows environment.

## How this could reach the network
The teacher turns its road into a steering recommendation. Save that command
alongside what the student sees. Train the student to predict the command,
then evaluate it driving alone. The road is not added as an extra network input.

Our existing training changes only 40 final steering weights and one bias;
those fixed incoming features may not support every planner decision. A richer
teacher may eventually require training earlier layers and recurrent sequences.
No imitation training is performed in this experiment.

See [[Imitation learning and loss#Learning a planning teacher]].

## Files and next action
- Dataset ZIP: workspace `kaggle/packages/rover_waypoint_teacher.zip`.
- Notebook: `docs/kaggle/kaggle_waypoint_teacher.ipynb`.
- Pasteable cell: `docs/kaggle/kaggle_waypoint_teacher_cell.py`.
- Instructions: `docs/guides/waypoint_teacher.md`.
- Planner: `searches/predictive/waypoint_teacher.py`.
- Checker: `searches/diagnostics/compare_waypoint_teachers.py`.
- Local pilot: `results/teacher/waypoint_comparison_20261105_173947_167388Z/`.
- [[waypoint_pilot_summary.json|Pilot summary]].
- Full returned run: `results/kaggle/waypoint_comparison_20261105_174918_833383Z/`.
- [[waypoint_full_summary.json|Full summary]] · [[waypoint_full_verification.json|Verification]].
- `comparison.csv` in the imported run compares every scenario directly.

Attach the ZIP dataset to a CPU notebook and Save Version / Save & Run All.
Outputs include both policies' per-scenario scores, full routes, plan counts,
comparison pictures, summary, and a downloadable result ZIP.

- [x] Implement the planner and checker.
- [x] Validate the local and packaged pilots.
- [x] Run all 30 scenarios on Kaggle and review the returned results.

Keep the established four-step teacher and 3.350656 network.
Teacher scores are not exported-network scores.

![[waypoint_full_map4.png]]

[[18 - Compare mask updates and route lookahead]] · [[20 - Retune mask 2 on lookahead routes]]
