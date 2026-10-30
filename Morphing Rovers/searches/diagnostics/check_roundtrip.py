import sys
from pathlib import Path

# Locate the shared path helper when running this file directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _paths import BASELINES
import numpy as np

from morphing_udp import udp , Rover

baseline = np.load(BASELINES / "baseline_6_649377.npy")
exported = np.asarray(Rover(baseline).chromosome)

print("Largest parameter difference:", np.max(np.abs(baseline-exported)))
print("Unmodified round-trip score: ", udp.fitness(exported)[0])