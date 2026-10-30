import sys
from pathlib import Path




# Locate the shared path helper when running this file directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _paths import BASELINES
import numpy as np

from morphing_udp import udp , Rover

baseline = np.load(BASELINES / "baseline_6_649377.npy")
rover = Rover(baseline)
raw_outputs  = []

def capture_output(layer, inputs, output):
    raw_outputs.append(output.detach().cpu().numpy().copy())

hook = rover.Control.output.register_forward_hook(capture_output)
udp.run_single_scenario(rover, 3,4)
hook.remove()

# print("Recorded controller calls:", len(raw_outputs))

outputs = np.concatenate(raw_outputs, axis=0)
# print("Output array shape:", outputs.shape)

mode_commands = outputs[:, 0]
steering_commands = outputs[:, 1]

print("Mode command range:",
      mode_commands.min(), mode_commands.max())

print("Positive mode commands (%):",
      100 * np.mean(mode_commands > 0))

print("Raw steering range:",
      steering_commands.min(), steering_commands.max())

print("Steering beyond clamp limits (%):",
      100 * np.mean(np.abs(steering_commands) > 1))