import sys
from pathlib import Path

# Locate the shared path helper when running this file directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from time import perf_counter

start_time = perf_counter()
from _paths import BASELINES, HIDDEN_RESULTS as RESULTS
import winsound
import numpy as np 
import torch
from morphing_udp import udp, Rover

rng = np.random.default_rng(44)

step_size = 0.001
number_of_trials = 10
RESULTS.mkdir(parents=True, exist_ok=True)
baseline_file = BASELINES / "baseline_6_649377.npy"
best_file = RESULTS / "best_hidden_bias_step_0_001.npy"


best_candidate = np.load(baseline_file)
best_score = udp.fitness(best_candidate)[0]

print("Starting score:", best_score, flush=True)

for trial in range(number_of_trials):
    rover = Rover(best_candidate)

    bias_changes = rng.normal(
                    loc=0.0,
                    scale=step_size,
                    size=rover.Control.lin4.bias.shape)
    rover.Control.lin4.bias += torch.tensor(
                                bias_changes,
                                dtype=rover.Control.lin4.bias.dtype)
    trial_candidate = rover.chromosome
    trial_score = udp.fitness(trial_candidate)[0]

    if trial_score < best_score:
        best_score = trial_score
        best_candidate = trial_candidate
    np.save(best_file, np.asarray(best_candidate))


    print("Trial: ", trial+1, "Score: ", trial_score, "Best:", best_score)    
    
print("Search finished! Best score:", best_score, flush=True)
print("Total minutes:", (perf_counter() - start_time) / 60)
winsound.MessageBeep()
    


