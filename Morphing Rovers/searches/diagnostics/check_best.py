import sys
from pathlib import Path

# Locate the shared path helper when running this file directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _paths import OUTPUT_RESULTS as RESULTS
import numpy as np

from morphing_udp import udp

best_file = RESULTS / "best_candidate.npy"
candidate = np.load(best_file)

score = udp.fitness(candidate)[0]
print("Saved candidate score:", score)
