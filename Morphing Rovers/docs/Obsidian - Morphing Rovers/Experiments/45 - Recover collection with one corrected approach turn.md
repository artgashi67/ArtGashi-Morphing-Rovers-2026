---
type: experiment
tags: [rovers/experiment]
method: Replay the same NN prefix and replace only steering at movement 395
kind: Controlled external steering diagnostic
scope: Map 6 Scenario 3; unchanged control and one-turn intervention
platform: Local CPU
status: complete
outcome: Turn correction from -4.53 to -41.76 degrees recovers collection on movement 396 at distance 2.32
---

# 45 - Recover collection with one corrected approach turn

[[00 - Start here|Project home]] · [[44 - Inspect a near-target failure of the working rover]] · [[Hooks and recording]]

## Question and result

The previous path inspection suggested a weak turn near the sample. Test whether
changing **one steering output** at movement **395** recovers collection, with
the rover otherwise reaching the same physical state and recurrent memory.

**It recovers collection on movement 396.** The only overridden command changes
the turn at movement 395 from **-4.52945 degrees** to **-41.76021 degrees**.

| Measurement | Original NN control | One corrected turn, then NN |
|---|---|---|
| Collected | No | **Yes** |
| Movement steps | 500 | **396** |
| Closest distance | 7.98087 | **2.32174** |
| Final distance | 35.01382 | **2.32174** |
| Fitness for this case | 2.665728 | **2.071351** |

These are scores for this one scenario. The saved working NN still has its
previous overall result, **3.099549 / 20 collections**. Its weights have not
learned the replacement command yet. The original **3.087070 / 17** fitness
winner and **3.159890 / 21** collection choice retain their existing records.

## How the intervention works

1. Replay the unchanged NN on the selected case and confirm every recorded
   route field exactly matches the cached failure. Save the tensors and physical
   state seen by the controller at movement 395. This replay recovers hidden
   memory, which the earlier path-only recording did not contain.
2. Start another copy of the same candidate and let it follow its own NN.
3. At the same movement, check exact position, heading, mode, cooldown, previous
   speed, terrain/state inputs, input memory and all native NN outputs against
   the control. Both runs have reached the same approach.
4. Predict the current movement using the old heading and current pre-morph
   speed. Aim from that reached position toward the sample. Divide the signed
   angle difference by the 45-degree turn limit and clip to [-1, 1].
5. Replace the steering output once. Keep the mode request and next memory
   returned by the NN. Subsequent commands come from the NN again.

The normalized command changes from **-0.1006545** to **-0.9280047**. Negative
turns have the same convention as the existing simulator.

## Why collection happens on the next movement

The simulator moves using its old heading and then applies the new turn.
Both runs therefore reach exactly the same position after movement **395**,
about **13.17715 units** from the sample. Their headings now differ.

Movement **396** uses that changed heading. The corrected rover reaches
**2.32174 units** from the sample, inside the radius of 6, and stops successfully.
The NN also computes its ordinary command on movement 396; it is not overridden.
The original control instead misses the radius and continues looping to 500.

## What this establishes

From this particular matched approach, a feasible steering correction is enough
to recover the sample. This is stronger evidence than observing a path or a
saturation percentage: steering was changed in a controlled intervention and
the outcome changed.

It does not identify which weights cause the weak original output, establish
general performance on other cases, or produce a better saved NN by itself.
A future learning experiment could use corrections on relevant approach states
and then evaluate the resulting NN on complete journeys. Training has not run
in this diagnostic.

## Verification and files

- Control route exactly reproduces cached x/y, heading, mode and speed fields.
- Physical state, all controller inputs, recurrent memory and NN outputs match
  exactly immediately before the replaced command.
- The full prefix matches; position, mode and speed still match after movement
  395. The prediction of that reached position matches exactly.
- Command logs contain exactly one override, at movement 395. Every other
  applied command equals that run's actual NN command.
- Both trajectories pass physical movement and turn-limit checks. Their scores
  and collection flags recheck from saved routes.
- Candidate parameters and baseline file hash are unchanged. No fitting,
  chromosome export, promotion or all-30-case score claim is made here.

Runner: `searches/diagnostics/test_approach_steering_correction.py` (default
`--step 395`). Run: `results/predictive/steering_correction_20261112_153741_728020Z/`.

The folder contains command and geometry CSVs, both route recordings,
`state_at_correction.npz` with terrain/state/input-memory/output-memory tensors,
physical-state JSON, settings, summary and the plot.

[[steering_correction_summary.json|Full metrics]] · [[steering_correction_verification.json|Verification]].

![[steering_correction.png]]
