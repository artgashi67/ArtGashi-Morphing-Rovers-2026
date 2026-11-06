# Improving mask coverage with small cell changes

Entry point: `searches/masks/search_mask_coverage.py`.

The earlier 25% mask-3 blend improved one selected patch but reduced speed on
1,032 original movement states. This search explicitly accounts for useful
matches that a replacement could lose. It makes a separate proposal for each
mask, using the same original four-step teacher candidate.

## What changes

A mask contains 121 values arranged as 11 by 11. The centre value stays fixed.
The search visits the other 120 coordinates in seeded shuffled order. At each
coordinate it tries adding and subtracting 0.02 to the current mask. Both trials
start from the same current mask. It accepts only the better eligible change.
It then makes a second pass with a smaller step, 0.005.

Accepted changes accumulate within that mask's search. Each new mask search
starts from the original candidate again, so the four proposals are independent.
All other masks and neural parameters remain fixed. Each cell must stay within
0.1 of its original value and within the challenge bounds. The current two-pass
setup can move a cell by at most 0.025.

This is coordinate search: make a small controlled change, measure it, and
retain it only when the scoring rules improve. It does not train the controller.

## What the screen measures

There are 7,409 saved terrain observations from the baseline teacher's routes.
For one proposal, calculate its speed on each patch. Combine that speed with
the unchanged other three masks to obtain the best available speed per patch.
The simulator's actual speed formula is used; final proposals are rechecked
with its scalar implementation.

Each scenario contributes one mean to the overall score. A long, difficult
journey therefore does not automatically outweigh several shorter journeys.
Scenarios 1-3 on each map guide coordinate search (18 cases). Scenarios 4-5
screen the four completed proposals (12 cases). These are all known challenge
recordings. They are not unseen maps, and selecting among the four proposals
uses the held-scenario results.

The objective, relative to unchanged masks, is:

```text
coverage gain
+ 0.5 × coverage gain on difficult patches
− 2 × lost speed on protected patches
```

Higher is better for this screen. A difficult patch has original best-of-four
speed below 0.5. A patch is protected for a mask if that mask was active for
movement or was uniquely the best match. The protected-loss term counts only
speed decreases; gains elsewhere do not cancel it before the penalty is applied.

Additional limits reject a proposal if:

- Any protected patch loses more than 0.02 speed factor.
- A scenario's mean speed on protected patches loses more than 0.002.
- A scenario's mean best-of-four coverage loses more than 0.001.

These weights and tolerances are explicit experimental choices, not proven
optimal settings or guarantees of unchanged mission behavior. Code checks them
on the search split and again on the final held-scenario screen.

## Why the fast screen is inexpensive

The terrain patches stay fixed. Their norms can be calculated once. Changing
one mask coordinate changes its dot product with each patch by just that
coordinate's patch values multiplied by the proposed change. The code updates
those products and the mask norm, then evaluates the speed formula for all
patches together. It does not simulate a new route for every cell adjustment.

The vectorized formula is checked against all four recorded baseline speed
columns. Every final mask is also scored using `velocity_function` on all
7,409 patches. Those checks compare the new numerical implementation with the
simulator rather than assuming they agree.

## Full journeys decide what to save

Only final proposals that improve the objective and satisfy the limits on both
splits qualify for mission evaluation. Ranking uses the smaller of their two
screen objectives. `--evaluate-top 2` evaluates at most two qualifying proposals.
The unchanged baseline is reused when candidate and library versions match.
Previously evaluated identical candidates are reused. New candidates receive
all 30 full four-step-teacher scenarios, with per-scenario checkpoints.

`best_teacher_candidate.npy` keeps the baseline unless full mean fitness falls.
This is a teacher-override result. It does not demonstrate improvement in the
exported neural controller. Fixed-patch protection cannot preserve performance
on terrain the changed rover encounters along a different route.

## Commands

Screen without running new journeys:

```powershell
.\.venv\Scripts\python.exe "Morphing Rovers/searches/masks/search_mask_coverage.py" --screen-only
```

Continue a saved screen and evaluate its two leading eligible proposals:

```powershell
.\.venv\Scripts\python.exe "Morphing Rovers/searches/masks/search_mask_coverage.py" --resume "PATH_TO_SAVED_RUN" --evaluate-top 2
```

Default execution screens proposals and evaluates at most one eligible proposal.

Evaluate the same small cell adjustments with the actual saved neural controller:

```powershell
.\.venv\Scripts\python.exe "Morphing Rovers/searches/masks/search_mask_coverage.py" --resume "PATH_TO_SAVED_RUN" --network-only --evaluate-top 2
```

This adds the learned coordinate **deltas** to the saved network champion's mask,
preserving its existing mask improvements. It does not replace that mask with
the teacher's original version. Each network trial still changes only one mask,
with all network weights/biases and other masks fixed. Its actual 30-scenario
score is compared with the cached 3.350656 network baseline. The recorded-patch
protection checks concern the original teacher masks, so their bounds are not
claims about these new neural-controller routes. Teacher and network winners
are retained independently in `best_teacher_candidate.npy` and
`best_network_candidate.npy`.

Outputs stay together in `results/masks/mask_coverage_TIMESTAMP/`: original
candidate, split indices, coordinate trial histories, four proposed candidates,
screen summaries, mask pictures, mission checkpoints, and the retained teacher.
