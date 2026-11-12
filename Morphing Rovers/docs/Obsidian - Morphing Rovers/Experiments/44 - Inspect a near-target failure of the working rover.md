---
type: experiment
tags: [rovers/experiment]
method: Offline path, movement and steering inspection of cached working-rover failures
kind: Saved-route diagnostic; no new journeys or parameter changes
scope: Rank ten failed cases; inspect Map 6 Scenario 3 and an existing successful NN route
platform: Local CPU
status: complete
outcome: Fast near-target loops miss the collection radius; step 395 makes a weak turn relative to direct geometric aim
---

# 44 - Inspect a near-target failure of the working rover

[[00 - Start here|Project home]] · [[43 - Test second-convolution strength on the working rover]]

## Why inspect behaviour

Several global layer-scale changes did not win. Instead of assuming less
saturation must improve performance, inspect what the selected **0.95 working
rover (3.099549 / 20)** actually does when it fails.

Rank its ten saved failures by their closest endpoint distance to the sample.
Nine end at the 500-step limit and one leaves the permitted map area. Select
**Map 6, Scenario 3**, the nearest miss. These are different failure behaviours;
one case does not explain all ten.

## What the saved path shows

| Measurement | Working rover, missed | Existing conv2 × 1.1 NN, collected here |
|---|---|---|
| Movement steps | 500 | 322 |
| Closest distance | 7.98 | 3.92 |
| Final distance | 35.01 | 3.92 |
| Mean speed factor | 0.831 | 0.777 |
| Path length | 4570.68 | 2752.95 |
| Case fitness | 2.665728 | 1.683300 |

Collection requires an endpoint within radius **6**. The working rover enters
within 44 units after movement 313, but then spends another **187 movements**
travelling roughly **1932 units**. Its mean speed over that tail is **0.939**,
with net angular winding around the target of about **3.45 turns**. The plotted
path shows repeated loops around the sample.

It comes closest after movement **396**, at **7.9809**, then continues for
another 104 movements and finishes **35.0138** away. No movement segment crosses
the collection circle with both endpoints outside, so this is not a skipped
endpoint collection in the saved path. It is moving fast without completing
the final approach.

## One concrete steering example

At movement **395**:

- Distance after movement: **13.1772**.
- Actual turn from the NN: **-4.5294 degrees**.
- Direct turn toward the sample from that reached position: **-41.7602 degrees**.
- Remaining heading error after the actual turn: **-37.2308 degrees**.

The direct turn is within the 45-degree limit at this step. The rover moves
using its old heading and then turns, so command 395 affects the heading used
for movement 396. With the recorded weak turn, movement 396 misses the radius.
By then the direct angle error is larger and the geometric suggestion clips to
-45 degrees.

This identifies an under-reaction relative to direct geometric aiming in this
approach. It does **not** prove a particular layer caused it. The plotted dashed
suggestion is calculated on fixed recorded states; it is not executed, not the
terrain-aware four-step teacher, and not guaranteed to optimize the journey.
Changing a turn also changes later terrain observations, speeds and memory.

## Comparison and decision

The existing conv2 × 1.1 NN reaches this same sample in **322 movements**, with
the same masks and physics. However its overall fitness is **3.229069 / 18**,
worse than working **3.099549 / 20**. Use it to illustrate a successful approach,
not as a replacement. Different histories and memory prevent this comparison
from isolating one command as the cause.

Keep all selected candidates unchanged. A focused next test would replay the
same working-rover approach and change steering at a chosen point, checking
that physical state and memory match before the intervention. That would test
whether a local correction can recover collection. It has **not** run here,
and an external correction would be a diagnostic rather than a saved-NN gain.

## Verification and files

All 30 working-route scores and collection flags recheck; the comparison's 30
scores and flags also recheck. Recorded motion matches old-heading displacement
and speed (maximum coordinate error in the selected case about 0.000122), and
turns respect the 45-degree limit. Working candidate hash remains unchanged.
No new simulator journeys, training, parameter changes or candidate promotions.
These are known-case observations, not unseen-map validation.

- Runner: `searches/diagnostics/inspect_working_failures.py`.
- Run: `results/predictive/working_failure_20261111_185507_550301Z/`.
- `failed_cases.csv`: ten failed cases ranked by closest approach.
- `working_steps.csv` and `comparison_steps.csv`: aligned movement, speed,
  distances, actual turns and geometric suggestions.
- [[working_failure_summary.json|Metrics and verification]] · [[working_failure_verification.json|Step 395 and reference checks]].

![[working_failure.png]]

Follow-up completed: [[45 - Recover collection with one corrected approach turn]].
