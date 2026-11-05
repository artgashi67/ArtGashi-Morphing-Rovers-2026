import sys
from pathlib import Path

from time import perf_counter

start = perf_counter()
# Locate the shared path helper when running this file directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _paths import BASELINES , MASK_RESULTS as RESULTS
import winsound
import numpy as np 
from morphing_udp import udp, Rover , SCENARIO_POSITIONS, velocity_function

baseline_file = BASELINES / "baseline_6_649377.npy"

best_candidate = np.load(baseline_file)
print("Evaluating baseline...", flush=True)
# best_score = udp.fitness(best_candidate)[0]

def evaluate_mask_matching(rover):
    winners = []

    for scenario_index in range(5):
        _, mode_view = udp.env.extract_local_view(SCENARIO_POSITIONS[3][scenario_index][0:2], 0 , 3)
        efficiencies = []
        for masks in range(4):
            mask = rover.form_masks[masks]
            efficiency = velocity_function(mask,mode_view)
            efficiencies.append(efficiency.item())
        best_mode = np.argmax(efficiencies)
        winners.append(efficiencies[best_mode])
    return winners

factors = [4.625,4.75,4.875]
for factor in factors:
    modified_rover = Rover(best_candidate)
    modified_rover.form_masks[1] *= factor


    modified_winners = evaluate_mask_matching(modified_rover)

    print("Factor: ",factor ," | Average: ",np.mean(modified_winners))

baseline_rover = Rover(best_candidate)
print("Baseline average: ", np.mean(evaluate_mask_matching(baseline_rover)))

print(f"Total time: {(perf_counter() - start) / 60:.2f} minutes", flush=True)
winsound.MessageBeep()