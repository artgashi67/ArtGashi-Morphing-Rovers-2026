"""Compare modest scaling changes to mode 1 using full mission fitness."""

import sys
from pathlib import Path
from time import perf_counter

start = perf_counter()

# Locate the shared paths and simulator.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _paths import BASELINES, MASK_RESULTS as RESULTS
import numpy as np
import winsound
from morphing_udp import udp, Rover

baseline_file = BASELINES / "baseline_6_649377.npy"
best_file = RESULTS / "best_mode1_scale_pair.npy"
report_file = RESULTS / "mode1_scale_pair.json"
RESULTS.mkdir(parents=True, exist_ok=True)

baseline_candidate = np.load(baseline_file, allow_pickle=False)
best_candidate = baseline_candidate.copy()
baseline_rover = Rover(baseline_candidate)
best_score = udp.fitness(baseline_candidate)[0]
factors = [0.95 , 1.05]
print("Baseline score: ", best_score)
for factor in factors:
    modified_rover = Rover(baseline_candidate)
    modified_rover.form_masks[1] *= factor
    modified_candidate = modified_rover.chromosome
    modified_score = udp.fitness(modified_candidate)[0]
    
    print("Factor: " , factor , "Modified score: " , modified_score)
    if (modified_score < best_score):
        best_score = modified_score

np.save(best_file, np.asarray(best_candidate))
print("Best score:", best_score, flush=True)       



print(f"Total time: {(perf_counter() - start) / 60:.2f} minutes", flush=True)
winsound.MessageBeep()
