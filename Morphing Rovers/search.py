import numpy as np 
import torch
from pathlib import Path
from morphing_udp import udp, Rover

rng = np.random.default_rng(42)

best_candidate = udp.example().copy()
best_score = 7.9318928718566895

step_size = 0.01
number_of_trials = 10
best_file = Path(__file__).with_name("best_candidate.npy")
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


    


