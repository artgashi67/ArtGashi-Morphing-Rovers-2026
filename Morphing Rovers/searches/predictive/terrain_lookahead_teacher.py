"""A local terrain-aware teacher; no global terrain is queried for planning.

Try several first turns, then continue with predictive steering for a short
horizon. Replan after each real step. Future morph requests are approximated by
holding the current network request; mode choice and cooldown follow simulator
rules. The actual simulator still evaluates the network's request each step.
"""

import sys
from pathlib import Path

import numpy as np
import torch
from torchvision.transforms import InterpolationMode
from torchvision.transforms.functional import rotate

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _paths import ROOT
from train_predictive_all_scenarios import predictive_steering
from morphing_udp import (MAX_DA, MAX_DV, MIN_BORDER_DISTANCE, MODE_COOLDOWN,
                          SAMPLE_RADIUS, SCENARIO_POSITIONS, VIEW_LEFT, udp,
                          velocity_function, minimal_angle_diff)


def local_mode_view(landscape, origin, position, heading):
    """Extract an 11x11 mode patch using only the currently observed 89x89 view."""
    offset = np.rint(position).astype(int) - np.rint(origin).astype(int)
    col = VIEW_LEFT + int(offset[0])
    row = VIEW_LEFT - int(offset[1])
    # A 17x17 square contains the interpolation footprint of a rotated 11x11.
    radius = 8
    if row-radius < 0 or col-radius < 0 or row+radius >= landscape.shape[-2] or col+radius >= landscape.shape[-1]:
        return None
    heights = landscape[row-radius:row+radius+1, col-radius:col+radius+1] * 255.0
    rotated = rotate(heights.unsqueeze(0), float(90-heading/np.pi*180),
                     InterpolationMode.BILINEAR).squeeze(0)
    patch = rotated[radius-5:radius+6, radius-5:radius+6]
    return patch - patch[5, 5] + 1


def predicted_step(position, heading, speed, command):
    # Match the simulator's ordering: move along OLD heading, THEN turn.
    direction = np.array([np.cos(heading), np.sin(heading)])
    return position + MAX_DV * speed * direction, heading + MAX_DA * command


def choose_turn(rover, landscape, target, map_index, morph_requested, horizon=4):
    if not 2 <= horizon <= 4:
        raise ValueError("Use 2 to 4 steps so all predicted terrain patches fit inside the current view.")
    origin = rover.position.detach().cpu().numpy().astype(float).copy()
    target = np.asarray(target, dtype=float)
    first_patch = local_mode_view(landscape, origin, origin, float(rover.angle))
    first_speed = float(velocity_function(rover.form_masks[rover.current_mode], first_patch))
    direct = predictive_steering(target-origin, float(rover.angle), first_speed)
    # The direct command is first, so ties preserve the existing teacher.
    commands = list(dict.fromkeys([direct, -1.0, -0.5, 0.0, 0.5, 1.0]))
    height, width = udp.env.heightmap_sizes[map_index]
    selected, lowest_cost = direct, float("inf")
    for first_command in commands:
        position, heading = origin.copy(), float(rover.angle)
        mode, cooldown = int(rover.current_mode), int(rover.cooldown)
        cost = float("inf")
        for step in range(horizon):
            patch = local_mode_view(landscape, origin, position, heading)
            if patch is None:
                break  # Do not look beyond the current observation.
            speed = float(velocity_function(rover.form_masks[mode], patch))
            command = first_command if step == 0 else predictive_steering(target-position, heading, speed)
            # Speed is measured BEFORE morphing, exactly as in the simulator.
            if cooldown == 0 and morph_requested:
                speeds = [float(velocity_function(mask, patch)) for mask in rover.form_masks]
                new_mode = int(np.argmax(speeds))
                if new_mode != mode:
                    cooldown = MODE_COOLDOWN + 1
                mode = new_mode
            if cooldown > 0:
                cooldown -= 1
            position, heading = predicted_step(position, heading, speed, command)
            if not (MIN_BORDER_DISTANCE <= position[0] <= width-MIN_BORDER_DISTANCE
                    and MIN_BORDER_DISTANCE <= position[1] <= height-MIN_BORDER_DISTANCE):
                break
            remaining = float(np.linalg.norm(target-position))
            if remaining <= SAMPLE_RADIUS:
                cost = float(step+1)
                break
            if step == horizon-1:
                # Time already spent plus an optimistic remaining-time estimate
                # and the minimum number of turns needed to face the target.
                vector = target-position
                bearing = float(np.arctan2(vector[1], vector[0]))
                turns = abs(float(minimal_angle_diff(bearing, heading))) / MAX_DA
                cost = horizon + remaining/MAX_DV + turns
        if cost < lowest_cost:
            lowest_cost, selected = cost, first_command
    return float(selected)


def run_terrain_teacher_scenario(rover, map_index, scenario_index, recording=None, horizon=4):
    target = SCENARIO_POSITIONS[map_index][scenario_index][2:4].cpu().numpy()

    def replace_steering(controller, inputs, output):
        mode_command, steering, memory = output
        command = choose_turn(rover, inputs[0], target, map_index,
                              bool(mode_command.item() > 0), horizon)
        return mode_command, torch.full_like(steering, command), memory

    hook = rover.Control.register_forward_hook(replace_steering)
    try:
        with torch.no_grad():
            return udp.run_single_scenario(rover, map_index, scenario_index, recording)
    finally:
        hook.remove()
