---
type: "experiment"
tags: ["rovers/experiment"]
method: "Direct predictive steering"
kind: "Teacher diagnostic"
scope: "All 30 scenarios"
platform: "Local"
status: "completed"
outcome: "Teacher improved all 30"
baseline_fitness: 6.6493772745132445
best_fitness: 2.3619526505470274
date: "2026-11-03"
---

# 09 - Predictive teacher validation

[[00 - Start here|Project home]] · [[Experiment register.base|Experiment table]]

The teacher predicts the rover’s next position using its current
heading and speed, then calculates a turn toward the sample.

Testing across all 30 scenarios:
- Baseline fitness: 6.649377
- Direct teacher fitness: 2.361953
- Samples collected: increased from 2/30 to 27/30
- Fitness improved in every scenario.

This tests the steering rule directly.
The next goal is to teach the prescribed neural network to
produce similarly useful steering commands.
## Precise local results
| Measure | Baseline network | Direct predictive teacher |
|---|---:|---:|
| Mean fitness | 6.6493772745 | 2.3619526505 |
| Samples collected | 2/30 | 27/30 |
| Scenarios with lower fitness | — | 30/30 |

The small difference from the familiar baseline value 6.6493773460 is in the
final decimal places of averaging; it is not a new candidate improvement.

Teacher misses: Map 2 / Scenario 1, Map 3 / Scenario 3, Map 6 / Scenario 5.

> [!important] Which system achieved this?
> The teacher supplied steering directly through a hook. This score does not
> belong to a trained or exported neural-network candidate.

The teacher reads position and current terrain-dependent speed from the
simulator. Learning that behavior with the prescribed network is a separate test.

## See the journeys
![[teacher_all_scenarios.png|1100]]

### Map 4 - our earlier difficult journeys
![[map_4_comparison.png|850]]

### Other maps
[[map_1_comparison.png]] · [[map_2_comparison.png]] · [[map_3_comparison.png]] ·
[[map_5_comparison.png]] · [[map_6_comparison.png]]

## Connections
The calculations: [[Predictive steering]].
The command replacement: [[Hooks and recording]].
The next experiment: [[10 - All-scenario imitation]].

## Evidence and code
- Script: `searches/predictive/test_predictive_teacher.py`
- Result folder: `results/teacher/predictive_teacher_20261103_194346_794055/`
- [[teacher_validation_summary.json|Saved summary]]
- [[teacher_validation_scores.csv|Saved per-scenario scores]]
