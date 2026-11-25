---
type: experiment
tags: [rovers/experiment, rovers/algorithms]
method: DE/rand/1/bin with cooldown replay; equal-budget random control
platform: Local CPU
status: complete
outcome: 2.182008 / 28; target unmet
---

# 62 - Differential Evolution versus random mask search

[[00 - Start here|Project home]] · [[61 - Joint CNN and mask Kaggle results]]

## Algorithm project question

Can Differential Evolution find better persistent rover forms than an
equal-budget random search? This is an explicit constrained optimization
experiment with representation, objective, pseudocode, stopping rule,
complexity and actual mission validation. DE and Adam appeared earlier in the
project too; this pilot makes the search mechanics and comparison central.

## What the algorithm searches

Eight values: four scales in [0.5, 2] and four blends in [0, 1] toward terrain
prototypes. Each prototype averages eight-frame blocks assigned to the form
with the best average speed over that block. All 30 cases contribute, with
equal case block weight before grouping. The search includes the unchanged
source forms. The NN and activation parameters stay fixed.

For each proposed candidate, replay the official greedy form selection,
eight-step cooldown and old-form movement delay on the exact recorded patches.
Estimate each case's deadline fraction from its mean speed and original route
efficiency. Smaller is better. A tuple prioritizes the number and magnitude of
violations of a 95% speed floor on previously collected cases before the worst
and mean deadline fractions. This is a screening proxy, not official fitness.

## DE/rand/1/bin, step by step

1. Start with eight candidate vectors, including the source rover.
2. For each parent, pick three different other candidates a, b and c.
3. Form a mutant: `a + 0.8 * (b - c)`, clipped into the parameter bounds.
4. Mix mutant coordinates with the parent, using probability 0.7 and forcing
   at least one mutant coordinate.
5. Keep the trial if its constraint/objective tuple is better than the parent.
6. Replace the population after the complete generation. Repeat five generations.

The budget is `8 + 5*8 = 48` calls. Random search gets the same initial eight
vectors and 40 independent uniform proposals. Equal call counts include shared
initial points; identical candidates reuse calculated data. Seed 44 reproduces
the experiment. See `docs/guides/persistent_mask_de.md` for full pseudocode,
complexity, constraints and the official algorithm reference.

## Screening comparison

| Method | Calls | Best feasible estimated worst deadline fraction |
|---|---:|---:|
| Starting rover | — | 1.388258512 |
| Differential Evolution | 48 | 1.325738511 |
| Random search | 48 | 1.388258512 |

![[persistent_de_search_comparison.png]]

DE improves the screening objective in this pilot. A value greater than one
still estimates a deadline miss. The random method's best screened vector is
the included source rover. Neither observation is an actual collection result.

## Complete native journeys

Each method receives two non-baseline shortlist slots. All four candidates
drive the full 30 native scenarios. Exact overlaps would reuse existing runs;
in this pilot the four candidates are distinct. Source scores are reused after
hash/runtime verification. There are no teacher overrides or NN training.

Baseline: **2.184912729 / 28 collections**.

| Method / candidate | Screen fraction | Native fitness | Collected | Lost earlier collections |
|---|---:|---:|---:|---|
| de: de_proposal_1 | 1.325739 | 2.215261491 | 26 | M4 S1, M5 S5 |
| de: de_proposal_2 | 1.365293 | 2.182007595 | 28 | None |
| random: random_proposal_1 | 1.389680 | 2.234776831 | 27 | M6 S5 |
| random: random_proposal_2 | 1.280167 | 2.176292018 | 26 | M1 S4, M6 S5 |

Selected: **de_proposal_2**, fitness **2.182007595**, collections
**28/30**, with 0.1330% fitness improvement over the source.
The selection retains every earlier successful collection. The target of
**30/30 and <=2.10 is still unmet**. The separate 27-sample fitness record remains
2.138032; earlier protected records are preserved.

The best screened DE proposal loses collections, while its runner-up improves
actual fitness slightly. The screen's ranking therefore does not reproduce
native mission ranking. Keep the real mission validation as the final decision.

## Verification, limits and next decision

- DE checks: bounded trials, expected evaluation count, deterministic seeds,
  non-worsening best rank, and improvement on a known quadratic objective.
- Unit mapping is exact; all 256 search-box corners are valid native exports.
- The batched official speed formula differs from recorded scalar factors by
  at most 2.38e-07; all recorded mode replays match.
- Selected improvement receives an independent save/load all-30 repeat;
  per-case scores and complete routes match exactly.
- Native case runs this pilot: 150. Both methods
  have the same screening and shortlist budgets. One seed and four real
  candidates do not establish general superiority of DE over random search.
- Frozen routes, averaged prototypes and a small search family are limitations.
  Known-case optimization is not unseen-terrain validation.
- Source: `searches/masks/search_persistent_masks_de.py`.
- Protected selection: `baselines/best_persistent_de_28_2_182008.npy`; adjacent JSON records provenance.
- [[persistent_de_results.json|Settings, checks, proxy and native results]].

This pilot provides a reproducible algorithm comparison and a small measured
gain. Before expanding its budget, explain the proxy/native mismatch and use
actual mission outcomes to guide any further search.
