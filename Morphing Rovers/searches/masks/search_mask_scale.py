import sys
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import winsound

start = perf_counter()

# Locate the shared paths and simulator.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _paths import BASELINES, MASK_RESULTS as RESULTS
from morphing_udp import udp, Rover, NUM_MODE_PARAMETERS

baseline_file = BASELINES / "baseline_6_649377.npy"
trial_file = RESULTS / "mode1_scale_4_75.npy"
report_file = RESULTS / "mode1_scale_4_75.json"

# Create the modified design from the unchanged baseline.
baseline = np.load(baseline_file, allow_pickle=False)
rover = Rover(baseline)
rover.form_masks[1] *= 4.75
trial = np.asarray(rover.chromosome)

# Check validity before spending time on simulations.
lower, upper = udp.get_bounds()

if not np.all(np.isfinite(trial)):
    raise ValueError("Candidate contains non-finite values.")

if not np.all((trial >= lower) & (trial <= upper)):
    raise ValueError("Candidate exceeds the challenge bounds.")

if not np.array_equal(
    trial[NUM_MODE_PARAMETERS:],
    baseline[NUM_MODE_PARAMETERS:]
):
    raise ValueError("Controller parameters unexpectedly changed.")

# Evaluate both designs under the same conditions.
print("Evaluating baseline...", flush=True)
baseline_score = udp.fitness(baseline)[0]
print("Baseline fitness:", baseline_score, flush=True)

print("Evaluating mode 1 scaled by 4.75...", flush=True)
trial_score = udp.fitness(trial)[0]
improved = trial_score < baseline_score

# Save the trial separately, even if it is worse.
RESULTS.mkdir(parents=True, exist_ok=True)
np.save(trial_file, trial)

report = {
    "mode_index": 1,
    "scale": 4.75,
    "baseline_fitness": baseline_score,
    "trial_fitness": trial_score,
    "improved": improved
}
report_file.write_text(json.dumps(report, indent=4))

print("\nBaseline fitness:", baseline_score)
print("Modified fitness:", trial_score)
print("Decision:", "Trial is better." if improved else "Keep baseline.")
print("Saved trial:", trial_file)
print("Saved report:", report_file)
print(f"Total time: {(perf_counter() - start) / 60:.2f} minutes")

winsound.MessageBeep()