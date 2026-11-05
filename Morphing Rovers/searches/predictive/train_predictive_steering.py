import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _paths import BASELINES

from morphing_udp import (
    udp, Rover, MAX_DV, MAX_DA,
    minimal_angle_diff, SCENARIO_POSITIONS
)

baseline_file = BASELINES / "baseline_6_649377.npy"
baseline = np.load(baseline_file, allow_pickle = False)

rover = Rover(baseline)
map_index = 3
scenario_index = 4
target_position = SCENARIO_POSITIONS[map_index][scenario_index][2:4]

def predictive_steering(distance_vector, heading, velocity_factor):
    direction = np.array([np.cos(heading), np.sin(heading)])

    displacement = MAX_DV * float(velocity_factor) * direction
    remaining_vector = np.asarray(distance_vector) - displacement

    target_angle = np.arctan2(remaining_vector[1], remaining_vector[0])
    
    error = minimal_angle_diff(target_angle,heading)

    command = np.clip(error/MAX_DA, -1.0,1.0)
    return float(command)

samples = []

def collect_sample(controller, inputs):
    landscape , state , previous_memory = inputs

    _ , mode_view = udp.env.extract_local_view(
        rover.position,rover.angle , map_index
    )

    velocity_factor = rover.velocity_calculation(mode_view)
    distance_vector = target_position - rover.position

    teacher_command = predictive_steering(
        distance_vector.detach().cpu().numpy(),
        float(rover.angle), float(velocity_factor)
    )

    samples.append({
        "landscape" : landscape.detach().clone(),
        "state" : state.detach().clone(),
        "memory" : previous_memory.detach().clone(),
        "target" : teacher_command 
    })


hook = rover.Control.register_forward_pre_hook(collect_sample)

try:
    udp.run_single_scenario(rover,map_index,scenario_index)
finally:    hook.remove()

print("Collected examples: ", len(samples))
if samples:
    print("First teacher command:", samples[0]["target"])
else:
    raise RuntimeError("The hook recorded no samples.")


first = samples[0]

print("Terrain:", first["landscape"].shape)
print("State:", first["state"].shape)
print("Memory:", first["memory"].shape)
import torch

landscapes = torch.stack([
    sample["landscape"] for sample in samples
]).unsqueeze(1)

states = torch.stack([
    sample["state"] for sample in samples
])

memories = torch.stack([
    sample["memory"].reshape(-1) for sample in samples
])

targets = torch.tensor(
    [sample["target"] for sample in samples],
    dtype=torch.float32
)

print("Terrain batch:", landscapes.shape)
print("State batch:", states.shape)
print("Memory batch:", memories.shape)
print("Targets:", targets.shape)


controller = rover.Control

with torch.no_grad():
    _, predictions, _ = controller(landscapes, states, memories)

    errors = predictions - targets
    mse = torch.mean(errors ** 2)
    mae = torch.mean(torch.abs(errors))

print("Mean squared steering error:", mse.item())
print("Mean absolute steering error:", mae.item())
print("Mean absolute turn error in degrees:", mae.item() * 45)

with torch.no_grad():
    _, predictions, features = controller(
        landscapes, states, memories
    )


student = Rover(baseline).Control

student.output.weight.requires_grad_(True)
student.output.bias.requires_grad_(True)

optimizer = torch.optim.Adam(
    student.output.parameters(),
    lr=0.001
)

print(features.shape)
