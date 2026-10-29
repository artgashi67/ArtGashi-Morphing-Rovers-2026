from _paths import RESULTS
import numpy as np

from morphing_udp import udp

best_file = RESULTS / "best_candidate.npy"
candidate = np.load(best_file)

score = udp.fitness(candidate)[0]
print("Saved candidate score:", score)
