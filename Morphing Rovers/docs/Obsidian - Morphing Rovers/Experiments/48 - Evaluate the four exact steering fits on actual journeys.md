---
type: experiment
tags: [rovers/experiment]
method: Export four exact steering fits and evaluate native NN journeys
kind: Full journey evaluation
scope: Four candidates times all 30 known scenarios
platform: Local CPU
status: complete
outcome: Best fitness remains 3.087070 / 17 collections (original_fitness_winner); best collection remains 21/30 at 3.159890 (existing_collection_winner).
---

# 48 - Evaluate the four exact steering fits on actual journeys

[[00 - Start here|Project home]] · [[47 - Diagnose fitting room and the cost of one forced correction]] · [[46 - Compare ordinary and stronger approach weighting]]

## Question

Do the lower-error exact fits from experiment 47, or the versions forced to
produce the successful approach command, actually improve the rover's journeys?

## What changed

Reuse all four saved coefficient vectors from experiment 47. Copy each vector's
40 weights and one bias into the steering output row of an independent copy of
the selected 0.95 rover. Save and reload the complete candidate before driving.
The mode-request output row, hidden and recurrent weights, masks, and activation
codes stay fixed. There is no new training in this experiment.

Each network drives all 30 scenarios using its own observations and recurrent
memory. The teacher never replaces a command during these evaluations. Existing
working, fitness and collection references and the two experiment-46 Adam fits
are compared using verified saved results instead of rerunning those journeys.

## Results

| Candidate | Mean fitness (lower is better) | Samples | Map 6 Scenario 3 collected |
|---|---:|---:|---|
| Working 0.95 reference | **3.099549** | 20/30 | No |
| Ordinary exact fit | **3.149343** | 20/30 | Yes |
| Ordinary with forced target | **5.534472** | 7/30 | No |
| Near x3 exact fit | **3.577398** | 17/30 | No |
| Near x3 with forced target | **5.119584** | 13/30 | No |


The earlier matched Adam fits scored **3.601783 / 15** (ordinary) and
**3.891836 / 17** (near x3). Exact fitting minimizes the recorded raw-MSE objective;
that guarantee says nothing about the minimum achievable complete-journey score.

The ordinary exact fit gains collections on **Map 1 Scenario 1, Map 5 Scenario 1,
and Map 6 Scenario 3**, but loses **Map 1 Scenario 2, Map 4 Scenario 1, and Map 6
Scenario 4** compared with the working rover. Thus both collect 20 samples.
It recovers the case we were investigating without reproducing the intervention's
turn at the recorded source observation: it takes a different route.

## Why the forced command is not a guaranteed recovery

The equality applies to **one recorded input feature vector** from the working
rover's movement 395. It is not an instruction to override movement 395 on every
new route. The new steering row also changes earlier turns, so the rover reaches
different positions with different observations and memory. It may never encounter
that recorded vector.

We check the saved float32 networks on the original observation: the forced
variants still produce the intended approximately **-41.76-degree** turn, within
0.01 degrees. This verifies the export, while the actual journeys test its wider
consequences. Fixed-observation accuracy and complete driving behaviour answer
different questions.

## Decision

Best fitness remains 3.087070 / 17 collections (original_fitness_winner); best collection remains 21/30 at 3.159890 (existing_collection_winner).

The selected working file stays at **3.099549 / 20**. Preserve all four new
candidate files as evidence and keep fitness and collection choices separate.
Do not infer from these tests alone that a particular hidden layer is defective.
No lin4 training was performed in this experiment.

## Verification and files

- Runner: `searches/predictive/test_approach_fit_journeys.py`.
- Run: `results/predictive/approach_fit_journeys_20261112_165052_608253Z/`.
- Four folders: `ordinary_best`, `ordinary_forced`, `near_x3_best`, `near_x3_forced`.
- Each contains the saved candidate, exported fit metrics, scenario scores,
  complete routes and per-case progress for resuming interrupted evaluations.
- `comparison.csv` and `scenario_comparison.csv` include the reused controls.
- Candidate bounds, unchanged parameter scope, roundtrip decoding, data hashes
  and native fixed-observation outputs are checked before evaluation.
- Fitness and collection flags for all **120 new journeys** are independently
  reconstructed from their recorded routes; reused routes are checked too.
  Maximum reconstruction error across checked routes is **0.00000317**.
- `best_candidate.npy` and `best_collection_candidate.npy` copy the selected
  winners into this result folder; original candidate files are preserved.
- Known challenge scenarios were used throughout; no held-out generalization
  claim is made.
- [[approach_fit_journeys_summary.json|Complete result summary]].

![[approach_fit_journeys.png]]
