import sys
from pathlib import Path

from time import perf_counter

start = perf_counter()
# Locate the shared path helper when running this file directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _paths import BASELINES , OUTPUT_RESULTS as RESULTS
import winsound
import numpy as np 
from morphing_udp import udp, Rover

offsets = [0.001,0.0001,0.00001]
baseline_file = BASELINES / "baseline_6_649377.npy"
best_file = RESULTS / "best_steering_coordinate.npy"


best_candidate = np.load(baseline_file)
print("Evaluating baseline...", flush=True)
best_score = udp.fitness(best_candidate)[0]

baseline_score = best_score
print(f"Baseline fitness: {baseline_score:.9f} (lower is better)", flush=True)
print("Parameter: output.bias[1] (steering bias)", flush=True)
for pair_number, offset in enumerate(offsets, start=1):
    rover1 = Rover(best_candidate)
    rover2 = Rover(best_candidate)

    rover1.Control.output.bias[1] += offset 
    rover2.Control.output.bias[1] -= offset 
     
    candidate1 = rover1.chromosome
    candidate2 = rover2.chromosome
    print(f"\nPair {pair_number}/{len(offsets)} | step size {offset:.6f}", flush=True)
    print(f"  Evaluating change {offset:+.6f}...", flush=True)
    score1 = udp.fitness(candidate1)[0]
    print(
        f"  Change {offset:+.6f} | fitness {score1:.9f} | "
        f"difference from baseline {score1 - baseline_score:+.9f}",
        flush=True,
    )
    print(f"  Evaluating change {-offset:+.6f}...", flush=True)
    score2 = udp.fitness(candidate2)[0]
    print(
        f"  Change {-offset:+.6f} | fitness {score2:.9f} | "
        f"difference from baseline {score2 - baseline_score:+.9f}",
        flush=True,
    )

    if(score1 < best_score and score1 <= score2):
        best_score = score1
        best_candidate = candidate1
        print(f"  Decision: accept {offset:+.6f}; stop testing smaller steps.", flush=True)
        break
    elif(score2 < best_score):
        best_score = score2
        best_candidate = candidate2
        print(f"  Decision: accept {-offset:+.6f}; stop testing smaller steps.", flush=True)
        break
    print("  Decision: reject both changes; keep the baseline.", flush=True)
else:
    print("\nAll three pairs completed without an improvement.", flush=True)
    

RESULTS.mkdir(parents=True, exist_ok=True)
np.save(best_file, np.asarray(best_candidate))
print("\nPaired test finished.", flush=True)
print(f"Baseline fitness: {baseline_score:.9f}", flush=True)
print(f"Best fitness:     {best_score:.9f}", flush=True)
print(f"Improvement:      {baseline_score - best_score:.9f}", flush=True)
print("Saved candidate to:", best_file, flush=True)
print(f"Total time: {(perf_counter() - start) / 60:.2f} minutes", flush=True)
winsound.MessageBeep()
    


