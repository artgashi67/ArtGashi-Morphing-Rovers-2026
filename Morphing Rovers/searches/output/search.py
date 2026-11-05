import sys
from pathlib import Path

# Locate the shared path helper when running this file directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _paths import OUTPUT_RESULTS as RESULTS
import winsound
import numpy as np 
import torch
from morphing_udp import udp, Rover

rng = np.random.default_rng(43)

step_size = 0.01
number_of_trials = 10
RESULTS.mkdir(parents=True, exist_ok=True)
best_file = RESULTS / "best_candidate.npy"
if best_file.exists():
    best_candidate = np.load(best_file)
else:
    best_candidate = udp.example().copy()

best_score = udp.fitness(best_candidate)[0]
print("Starting score:", best_score, flush=True)

for trial in range(number_of_trials):
    rover = Rover(best_candidate)
    weight_changes = rng.normal(
        loc=0.0, 
        scale=step_size,
        size=rover.Control.output.weight.shape)
    rover.Control.output.weight += torch.tensor(
        weight_changes,
        dtype=rover.Control.output.weight.dtype)

    bias_changes = rng.normal(
        loc=0.0,
        scale=step_size,
        size=rover.Control.output.bias.shape)
    rover.Control.output.bias += torch.tensor(
        bias_changes,
        dtype=rover.Control.output.bias.dtype
    )
    trial_candidate = rover.chromosome
    trial_score = udp.fitness(trial_candidate)[0]

    if trial_score < best_score:
        best_score = trial_score
        best_candidate = trial_candidate
    np.save(best_file, np.asarray(best_candidate))


    print("Trial: ", trial+1, "Score: ", trial_score, "Best:", best_score)    
    
print("Search finished! Best score:", best_score, flush=True)
winsound.MessageBeep()
    


