import sys
from pathlib import Path

# Locate the shared path helper when running this file directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _paths import ROOT
from morphing_udp import udp, Rover

original = udp.example()

baseline_score = udp.fitness(original)[0]
print("Baseline: ", baseline_score, flush=True)

rover = Rover(original)

before = rover.Control.output.bias[1].item()
rover.Control.output.bias[1] += 0.1
after = rover.Control.output.bias[1].item()

print("Steering bias before:", before)
print("Steering bias after:", after)

trial = rover.chromosome

# Evaluate exactly the same modified candidate twice.
for repeat in range(2):
    score = udp.fitness(trial)[0]
    print("Trial", repeat + 1, "score:", score, flush=True)
