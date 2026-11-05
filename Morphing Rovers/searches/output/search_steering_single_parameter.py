import sys
from pathlib import Path

from time import perf_counter

start = perf_counter()
# Locate the shared path helper when running this file directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _paths import BASELINES, OUTPUT_RESULTS as RESULTS
import winsound
import numpy as np 
from morphing_udp import udp, Rover

rng = np.random.default_rng(44)
offsets = [-0.001,0.001]
step_size = 0.01
number_of_trials = 10
RESULTS.mkdir(parents=True, exist_ok=True)
baseline_file = BASELINES / "baseline_6_649377.npy"
best_file = RESULTS / "best_steering_single_parameter.npy"

best_candidate = np.load(baseline_file)
best_score = udp.fitness(best_candidate)[0]

print("Starting score:", best_score, flush=True)

for offset in offsets:
    rover = Rover(best_candidate)
    parameter_index = rng.integers(0,41)

    if(parameter_index < 40):
        rover.Control.output.weight[1, parameter_index] += offset
    else:
        rover.Control.output.bias[1] += offset



    candidate = rover.chromosome
    score = udp.fitness(candidate)[0]

    if score < best_score:
        best_score = score
        best_candidate = candidate

    print(
    f"Changed parameter {parameter_index}",
    "| Change:", offset,
    "| Score:", score,
    "| Best:", best_score
)
    np.save(best_file, np.asarray(best_candidate))       
   
print("Search finished!|Seed: |" , 44,"best score:", best_score, flush=True)
print("Total minutes:", (perf_counter() - start) / 60)
winsound.MessageBeep()
    


