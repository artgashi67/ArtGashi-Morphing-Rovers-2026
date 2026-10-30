import sys
from pathlib import Path

from time import perf_counter

start = perf_counter()
# Locate the shared path helper when running this file directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _paths import BASELINES
import winsound
import numpy as np 
from morphing_udp import udp, Rover

offsets = [-0.001,0.001]
baseline_file = BASELINES / "baseline_6_649377.npy"

best_candidate = np.load(baseline_file)
best_score = udp.fitness(best_candidate)[0]

print("Starting score:", best_score, flush=True)

for offset in offsets:
    rover = Rover(best_candidate)
    rover.Control.output.bias[1] += offset


    candidate = rover.chromosome
    score = udp.fitness(candidate)[0]


    print(
    "Change:", offset,
    "| Score:", score,
    "| Baseline:", best_score
)     
   
print("Paired test finished! Baseline score:", best_score, flush=True)
print("Total minutes:", (perf_counter() - start) / 60)
winsound.MessageBeep()
    


