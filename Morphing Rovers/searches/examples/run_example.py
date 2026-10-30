"""Load and evaluate ESA's supplied example rover."""

import sys
from pathlib import Path

# Locate the shared path helper when running this file directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _paths import ROOT
from time import perf_counter

from morphing_udp import udp


candidate = udp.example()
print("Candidate shape:", candidate.shape)
print("First 5 values:", candidate[:5])

print("Evaluating the example rover...", flush=True)
start = perf_counter()
score = udp.fitness(candidate)
print("Fitness (lower is better):", score)
print("Evaluation time in seconds:", round(perf_counter() - start, 2))
udp.plot(candidate)
