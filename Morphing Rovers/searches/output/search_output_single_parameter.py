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

rng = np.random.default_rng(45)

step_size = 0.01
number_of_trials = 10
RESULTS.mkdir(parents=True, exist_ok=True)
baseline_file = BASELINES / "baseline_6_649377.npy"
best_file = RESULTS / "best_output_single_parameter.npy"

best_candidate = np.load(baseline_file)
best_score = udp.fitness(best_candidate)[0]

print("Starting score:", best_score, flush=True)

for trial in range(number_of_trials):
    rover = Rover(best_candidate)
    parameter_index = rng.integers(0,82)
    change = rng.normal(loc=0.0, scale=step_size)

    if(parameter_index < 80):
        row = parameter_index // 40
        column = parameter_index % 40
        rover.Control.output.weight[row, column] += change
    else:
        bias_index = parameter_index - 80 
        rover.Control.output.bias[bias_index] += change



    candidate = rover.chromosome
    score = udp.fitness(candidate)[0]

    if score < best_score:
        best_score = score
        best_candidate = candidate

    print(
    f"Changed parameter {parameter_index}",
    "| Change:", change,
    "| Score:", score,
    "| Best:", best_score
)
    np.save(best_file, np.asarray(best_candidate))       
   
print("Search finished! Best score:", best_score, flush=True)
print("Total minutes:", (perf_counter() - start) / 60)
winsound.MessageBeep()
    


