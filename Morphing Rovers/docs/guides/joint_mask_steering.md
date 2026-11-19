# Adapt masks and steering together

The user's completion target is **30/30 samples and mean fitness <= 2.10**.
Lower fitness with all 30 is welcome. The machine-readable requirement lives in
`docs/project_target.json`. An exported native rover must pass the target;
an external teacher controlling its turns does not count.

## Why these parts interact

A mask change affects speed, where the next movement ends, which terrain is
observed next, mode choices and recurrent state. The controller's old examples
describe the previous rover's behaviour. We therefore collect fresh advice on
the changed rover's own native journeys, then train its steering/state/memory.

## Stage 1: propose useful forms

`searches/predictive/fit_joint_rover_masks.py` fits all 484 mask values using
all 9,506 verified terrain patches from the current rover. Each scenario has
equal total weight, with a configurable extra weight for the two missed cases.
The network stays fixed during this stage. Mask centres may learn but remain
positive, as required by the challenge bounds.

The differentiable part is the official terrain-to-mask speed calculation on
fixed patches. Adam maximizes a mixture of best available speed and speed of the
original active form, with penalties for damaging coverage and drifting too far.
The whole simulator's fitness is not differentiated. A better patch objective
is only a proposal, so actual teacher probes check the two failed missions.
Those probes help choose forms for the next stage and remain diagnostics.

## Stage 2: adapt the controller

`searches/predictive/adapt_steering_to_masks.py` compares selected new mask sets
with an original-mask control. All start from the same verified 28-sample NN.

1. Drive each candidate normally on all 30 cases. A hook records exact terrain
   features, state inputs, old memory, commands and suggested teacher turns.
   Advice does not replace the NN command during collection.
2. Use predictive aim within 44 units of the sample and the established four-step
   terrain teacher farther away. Advice uses the current forms and current state.
3. Verify cached features against the native network and prove the initial
   student exports the exact starting candidate.
4. Train `inp`, `lin3`, `lin4`, `recurr` and steering output row 1: 5,321 values.
   Convolutions, terrain projection, activations and morph-request row 0 stay fixed.
5. Use the same seeded case/start-fraction schedule for all arms: eight streams,
   16-step windows, fresh Adam at 0.0001, checkpoints at 100 and 300 updates.
   Generated memory carries through a window. Short cases are padded and masked.
6. Export each checkpoint, verify bounds/scope/exact decoding, and drive all
   30 complete native missions. Learning to copy advice alone is insufficient.

The control is important: if extra steering training helps just as much with
the old masks, we should not attribute the whole gain to the new forms.

## Selection and completion

Keep a collection leader (most samples, then lower fitness) and a separate
fitness leader. Earlier protected candidates remain preserved. Every newly
selected leader receives an independent save/load all-30 repeat, including
exact score and route comparison.

Stop the study early if an exported rover collects all 30 and reaches <=2.10.
Then check the public `udp.fitness` entry point as well. Teacher probes and
training loss cannot satisfy this rule. All results concern the 30 known cases.

## Running the stages

```powershell
.\.venv\Scripts\python.exe "Morphing Rovers/searches/predictive/fit_joint_rover_masks.py"
```

The optional `--missed-case-weight 8` puts more emphasis on missed cases while
retaining all recorded terrain. This setting is an experimental choice, not a
guarantee of recovering a sample.

Choose the saved mask proposals using their actual feasibility results, then:

```powershell
.\.venv\Scripts\python.exe "Morphing Rovers/searches/predictive/adapt_steering_to_masks.py" --mask-candidates "FIRST_CANDIDATE.npy" "SECOND_CANDIDATE.npy"
```

The original-mask control is added automatically. Both scripts accept `--resume
FOLDER` with the same other arguments and enforce source/runtime/input identity.
Completed cases are cached. Training replay uses the saved deterministic schedule.
Every candidate, data set and training checkpoint remains in its result folder.

## Optional CNN follow-up

The completed local study keeps CNN features fixed. Optional `--learn-conv2`
adapts the second convolution as well, for 7,385 trainable values. Native images
are reconstructed from recorded positions and checked against cached features.
The portable matched three-arm run uses deadline-fitted forms and an original
control with fresh runtime references. See `joint_target30_kaggle.md` and
Obsidian experiment 60 for local results and the prepared background campaign.
