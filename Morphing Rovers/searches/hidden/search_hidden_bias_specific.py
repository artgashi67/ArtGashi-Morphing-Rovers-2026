import sys
from pathlib import Path

# Locate the shared path helper when running this file directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from time import perf_counter

start_time = perf_counter()
from _paths import BASELINES, HIDDEN_RESULTS as RESULTS
import winsound
import numpy as np 
from morphing_udp import udp, Rover

bias_change = [-0.00001]
RESULTS.mkdir(parents=True, exist_ok=True)
baseline_file = BASELINES / "baseline_6_649377.npy"

best_candidate = np.load(baseline_file)
print("BASELINE", flush=True)
score_list, _ = udp.pretty(best_candidate)
best_score = score_list[0]

print("Starting score:", best_score, flush=True)


for bias in bias_change:
        rover = Rover(best_candidate)
        rover.Control.lin4.bias[0] += bias
        trial_candidate = rover.chromosome
        print("MODIFIED: bias 0 change =", bias, flush=True)
        score_list, _ = udp.pretty(trial_candidate)
        trial_score = score_list[0]
        
        # if trial_score < best_score:
        #         best_score = trial_score
        #         best_candidate = trial_candidate
        
        print("Bias[0] change: ", bias, "| Score: ", trial_score, " | best:", best_score)   

     
    
print("Search finished! Best score:", best_score, flush=True)
print("Total minutes:", (perf_counter() - start_time) / 60)
winsound.MessageBeep()
    


