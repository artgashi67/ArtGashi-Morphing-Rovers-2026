import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _paths import ROOT , BASELINES

import numpy as np
from morphing_udp import udp, Rover, MAX_DV, MAX_DA, minimal_angle_diff, SCENARIO_POSITIONS

baseline_file = BASELINES / "baseline_6_649377.npy"
baseline = np.load(baseline_file)
rover = Rover(baseline)

calls = []

def steering_prediction(distance_vector, heading, velocity_factor):
    direction = np.array([np.cos(heading), np.sin(heading)])
    displacement = MAX_DV * float(velocity_factor) * direction
    remaining_vector = np.asarray(distance_vector) - displacement
    target_angle = np.arctan2(remaining_vector[1] , remaining_vector[0])
    error = minimal_angle_diff(target_angle, heading)
    return float(np.clip(error / MAX_DA, -1.0,1.0))

teacher_commands = []
target_position = SCENARIO_POSITIONS[3][4][2:4]
def observe_controller(controller, inputs):

    state = inputs[1]
    angle_error = state[2].item()
    calls.append(angle_error)
    _, mode_view = udp.env.extract_local_view(rover.position, rover.angle , 3)
    velocity_factor = rover.velocity_calculation(mode_view)
    distance_vector = target_position - rover.position
    teacher_command = steering_prediction(distance_vector, rover.angle , velocity_factor)
    teacher_commands.append(teacher_command)
    

hook = rover.Control.register_forward_pre_hook(observe_controller)
result = udp.run_single_scenario(rover, 3 ,4)
hook.remove()
print(len(teacher_commands) , teacher_commands[:5])


    