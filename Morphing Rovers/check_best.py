from pathlib import Path
import numpy as np

from morphing_udp import udp

best_file = Path(__file__).with_name("best_candidate.npy")
candidate = np.load(best_file)

score = udp.fitness(candidate)[0]
print("Saved candidate score:", score)