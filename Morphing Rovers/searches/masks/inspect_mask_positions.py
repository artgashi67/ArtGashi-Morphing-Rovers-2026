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

def evaluate_mask_matching(rover):
    winners = []
    headings = [0, np.pi/2, np.pi, 3*np.pi/2]

    for map_index in range(6):            
        for scenario_index in range(5):
            position = SCENARIO_POSITIONS[map_index][scenario_index][0:2]
            for heading in headings: 
                    _, mode_view = udp.env.extract_local_view(position, heading , map_index)
                    efficiencies = []     
                    for mode_index in range(4):
                        mask = rover.form_masks[mode_index]
                        efficiency = velocity_function(mask,mode_view)
                        efficiencies.append(efficiency.item())
                    winners.append(max(efficiencies))
    assert len(winners) == 120, f"Expected 120 patches, got {len(winners)}"
    return winners



modified_rover = Rover(best_candidate)
modified_rover.form_masks[1] *= 4.75
baseline_rover = Rover(best_candidate)

modified_winners = evaluate_mask_matching(modified_rover)
baseline_winners = evaluate_mask_matching(baseline_rover)
print("Modified average:", np.mean(modified_winners))
print("Baseline average: ", np.mean(baseline_winners))

print(f"Total time: {(perf_counter() - start) / 60:.2f} minutes", flush=True)
winsound.MessageBeep()