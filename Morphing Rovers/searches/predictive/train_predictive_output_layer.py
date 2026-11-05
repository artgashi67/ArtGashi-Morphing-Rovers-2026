import sys 
from pathlib import Path
import numpy as np
import torch
from time import perf_counter
start = perf_counter()
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _paths import BASELINES, PREDICTIVE_RESULTS as RESULTS
from morphing_udp import Rover, udp, MAX_DV , MAX_DA,FLOAT_MAX,FLOAT_MIN, minimal_angle_diff, SCENARIO_POSITIONS
baseline_file = BASELINES / "baseline_6_649377.npy"
student_file = RESULTS / "predictive_output_layer_candidate.npy"
baseline = np.load(baseline_file)

rover = Rover(baseline)
map_index = 3
scenario_index = 4
target_position = SCENARIO_POSITIONS[map_index][scenario_index][2:4]
samples = []
baseline_result = udp.run_single_scenario(rover, map_index, scenario_index)


def predictive_steering(distance_vector, heading ,velocity_factor):
    direction = np.array([np.cos(heading), np.sin(heading)])
    displacement = MAX_DV * float(velocity_factor) * direction
    remaining_angle = np.asarray(distance_vector) - displacement
    target_angle = np.arctan2(remaining_angle[1], remaining_angle[0])
    error = minimal_angle_diff(target_angle, heading)
    return float(np.clip(error / MAX_DA, -1.0, 1.0))

samples = []
def collect_sample(controller, inputs):
    landscape , state, memory = inputs
    _ , mode_view = udp.env.extract_local_view(rover.position, rover.angle, map_index)
    velocity_factor = rover.velocity_calculation(mode_view)
    distance_vector = target_position - rover.position
    teacher_command = predictive_steering(
                        distance_vector.detach().cpu().numpy()
                        , float(rover.angle), float(velocity_factor))
    samples.append({
        "landscape": landscape.detach().clone(),
        "state" : state.detach().clone(),
        "memory" : memory.detach().clone(),
        "target" : teacher_command
    })


print("Collecting examples from Map 4, Scenario 5", flush=True)
hook = rover.Control.register_forward_pre_hook(collect_sample)

try:
    udp.run_single_scenario(rover, map_index, scenario_index)
finally:
    hook.remove()


if not samples:
    raise RuntimeError("The hook recorded no samples.")
print("Collected examples:", len(samples), flush=True)


landscapes = torch.stack([s["landscape"] for s in samples]).unsqueeze(1)
states = torch.stack([s["state"] for s in samples])
memories = torch.stack([s["memory"].reshape(-1) for s in samples])
targets = torch.tensor([s["target"] for s in samples], dtype = torch.float32)


controller = rover.Control
with torch.no_grad():
    _, predictions , features = controller(landscapes, states, memories)
    errors = predictions - targets 
    mse = torch.mean(errors ** 2)
    mae = torch.mean(torch.abs(errors))


print("Feature batch:", features.shape)
print("Before training - command MSE:", mse.item())
print("Before training - command MAE:", mae.item())
print("Before training - turn error in degrees:", mae.item() * MAX_DA * 180 / np.pi)

student = Rover(baseline).Control
student.output.weight.requires_grad_(True)
student.output.bias.requires_grad_(True)
optimizer = torch.optim.Adam(student.output.parameters(), lr = 0.001)
epochs = 100

for epoch in range(epochs):
   raw_outputs = student.output(features)
   raw_steering = raw_outputs[:, 1] 

   loss = ((raw_steering - targets) ** 2).mean()
   optimizer.zero_grad()
   loss.backward()
   optimizer.step()
   with torch.no_grad():
    student.output.weight[1].clamp_(-100,100)
    student.output.weight[1].clamp_(-100,100)

    if (epoch + 1) % 20 == 0 :  
        print("Epoch:", epoch + 1, "| Raw steering MSE:", loss.item())

with torch.no_grad():
    trained_commands = student.output(features)[:,1].clamp(-1,1) 

trained_rover = Rover(baseline)
trained_rover.Control = student
trained_candidate = np.asarray(trained_rover.chromosome)

RESULTS.mkdir(parents=True, exist_ok=True)
np.save(student_file, trained_candidate)

evaluation_rover = Rover(trained_candidate)

with torch.no_grad():
    trained_result = udp.run_single_scenario(evaluation_rover,map_index, scenario_index)

baseline_fitness = (1 + baseline_result[0]) * baseline_result[1]
trained_fitness = (1 + trained_result[0]) * trained_result[1]

print("Baseline scenario fitness:", float(baseline_fitness))
print("Trained scenario fitness:", float(trained_fitness))
print("Baseline collected sample:", float(baseline_result[0]) == 0)
print("Trained collected sample:", float(trained_result[0]) == 0)

print(f"Elapsed time: {(perf_counter() - start) / 60:.2f} minutes", flush=True)
if sys.platform == "win32":
    import winsound
    winsound.MessageBeep()