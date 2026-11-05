"""Plan local waypoints from the visible 89x89 terrain, then follow and replan.

This is a diagnostic teacher, not an exported neural network. Graph travel costs
approximate speed using the predicted post-command form; they do not simulate
future neural mode requests or exact turning trajectories. Real movement still
obeys the unchanged simulator. No terrain outside the current view is queried.
"""

import heapq
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _paths import ROOT
from terrain_lookahead_teacher import local_mode_view, choose_turn, predicted_step
from train_predictive_all_scenarios import predictive_steering
from morphing_udp import MAX_DA, MAX_DV, MIN_BORDER_DISTANCE, SCENARIO_POSITIONS, udp, velocity_function, minimal_angle_diff


class LocalWaypointTeacher:
    def __init__(self, replan_steps=6):
        if replan_steps < 1:
            raise ValueError("Replan interval must be positive.")
        self.replan_steps = replan_steps
        self.route = None
        self.origin = None
        self.mode = None
        self.age = 0
        self.index = 0
        self.stats = {"controller_calls": 0, "plans": 0, "near_target_fallbacks": 0,
                      "planning_failures": 0, "sampled_patches": 0}

    def plan(self, rover, landscape, target, map_index, speed, mode):
        """Dijkstra search over position AND incoming direction on a 9x9 grid."""
        origin = rover.position.detach().cpu().numpy().astype(float).copy()
        heading = float(rover.angle)
        predicted_position, _ = predicted_step(origin, heading, speed, 0.0)
        offsets = np.arange(-32.0, 33.0, 8.0)
        height, width = udp.env.heightmap_sizes[map_index]
        cells = {}
        for iy, dy in enumerate(offsets):
            for ix, dx in enumerate(offsets):
                position = origin + [dx, dy]
                if (MIN_BORDER_DISTANCE <= position[0] <= width-MIN_BORDER_DISTANCE and
                        MIN_BORDER_DISTANCE <= position[1] <= height-MIN_BORDER_DISTANCE):
                    cells[iy, ix] = position
        if not cells:
            return None
        start_cell = min(cells, key=lambda cell: float(np.linalg.norm(cells[cell]-predicted_position)))
        toward_target = target-predicted_position
        target_distance = float(np.linalg.norm(toward_target))
        if target_distance == 0:
            return None
        unit_target = toward_target/target_distance
        inside = bool(np.all(np.abs(target-origin) <= 32))
        if inside:
            goals = {min(cells, key=lambda cell: float(np.linalg.norm(cells[cell]-target)))}
        else:
            # Exit toward the target, rather than repeatedly choosing fast
            # sideways/backwards terrain with no progress toward collection.
            goals = {cell for cell, position in cells.items()
                     if (cell[0] in [0, 8] or cell[1] in [0, 8])
                     and float(np.dot(position-predicted_position, unit_target)) >= 8}
        if not goals:
            return None

        directions = [(0, 1), (-1, 1), (-1, 0), (-1, -1),
                      (0, -1), (1, -1), (1, 0), (1, 1)]
        # Grid y indices increase with WORLD y; image-row reversal happens only
        # inside local_mode_view when sampling the terrain tensor.
        angles = [float(np.arctan2(dy, dx)) for dy, dx in directions]
        speeds = {}

        def cell_speed(cell, direction):
            key = (cell, direction)
            if key not in speeds:
                patch = local_mode_view(landscape, origin, cells[cell], angles[direction])
                if patch is None:
                    raise ValueError("Planning grid sampled outside the visible terrain.")
                speeds[key] = float(velocity_function(rover.form_masks[mode], patch))
                self.stats["sampled_patches"] += 1
            return max(speeds[key], 1e-6)

        start = (start_cell[0], start_cell[1], -1)
        distances, previous = {start: 0.0}, {}
        queue = [(0.0, start)]
        winner, winner_cost = None, float("inf")
        while queue:
            cost, state = heapq.heappop(queue)
            if cost != distances.get(state):
                continue
            cell = state[:2]
            if cell in goals:
                # Outside the view, remaining distance/max speed is only an
                # optimistic estimate. No hidden terrain is inspected.
                terminal = float(np.linalg.norm(target-cells[cell])) / MAX_DV
                if cost+terminal < winner_cost:
                    winner, winner_cost = state, cost+terminal
            incoming = heading if state[2] == -1 else angles[state[2]]
            for direction, (dy, dx) in enumerate(directions):
                neighbor = (cell[0]+dy, cell[1]+dx)
                if neighbor not in cells:
                    continue
                # Trapezoidal approximation of time: average inverse speed
                # at edge endpoints, plus a heuristic turning-time penalty.
                length = float(np.linalg.norm(cells[neighbor]-cells[cell]))
                travel = length/MAX_DV * 0.5 * (1/cell_speed(cell, direction)+1/cell_speed(neighbor, direction))
                turn = abs(float(minimal_angle_diff(angles[direction], incoming))) / MAX_DA
                new_cost = cost+travel+turn
                next_state = (neighbor[0], neighbor[1], direction)
                if new_cost < distances.get(next_state, float("inf")):
                    distances[next_state], previous[next_state] = new_cost, state
                    heapq.heappush(queue, (new_cost, next_state))
        if winner is None:
            return None
        route = []
        state = winner
        while True:
            route.append(cells[state[:2]])
            if state == start:
                break
            state = previous[state]
        route.reverse()
        if inside:
            route.append(target.copy())
        return np.array(route)

    def command(self, rover, landscape, target, map_index, morph_requested):
        self.stats["controller_calls"] += 1
        position = rover.position.detach().cpu().numpy().astype(float).copy()
        target = np.asarray(target, dtype=float)
        patch = local_mode_view(landscape, position, position, float(rover.angle))
        speed = float(velocity_function(rover.form_masks[rover.current_mode], patch))
        # Keep the proven four-step controller for the collection maneuver.
        if float(np.linalg.norm(target-position)) < max(18.0, 2*MAX_DV*speed):
            self.stats["near_target_fallbacks"] += 1
            return choose_turn(rover, landscape, target, map_index, morph_requested, 4)
        mode = int(rover.current_mode)
        if rover.cooldown == 0 and morph_requested:
            mode = int(rover.get_best_mode(patch))
        predicted_position, _ = predicted_step(position, float(rover.angle), speed, 0)
        stale = self.route is None or mode != self.mode or self.age >= self.replan_steps
        if not stale:
            remaining = self.route[self.index:]
            stale = (float(np.min(np.linalg.norm(remaining-position, axis=1))) > 12 or
                     float(np.max(np.abs(position-self.origin))) > 24 or
                     float(np.linalg.norm(self.route[-1]-position)) < 12)
        if stale:
            self.stats["plans"] += 1
            route = self.plan(rover, landscape, target, map_index, speed, mode)
            if route is None:
                self.stats["planning_failures"] += 1
                self.route = None
                return choose_turn(rover, landscape, target, map_index, morph_requested, 4)
            self.route, self.origin, self.mode = route, position.copy(), mode
            self.age, self.index = 0, 0
        self.index += int(np.argmin(np.linalg.norm(self.route[self.index:]-predicted_position, axis=1)))
        # Aim ahead along the path so tiny, already-passed grid points do not
        # cause a sharp turn back. Exact curved tracking is still approximate.
        aim = self.index
        look_distance = max(12.0, 2*MAX_DV*speed)
        along = float(np.linalg.norm(self.route[aim]-predicted_position))
        while aim < len(self.route)-1 and along < look_distance:
            along += float(np.linalg.norm(self.route[aim+1]-self.route[aim]))
            aim += 1
        self.age += 1
        return predictive_steering(self.route[aim]-position, float(rover.angle), speed)


def run_waypoint_scenario(rover, map_index, scenario_index, recording=None, replan_steps=6):
    teacher = LocalWaypointTeacher(replan_steps)
    target = SCENARIO_POSITIONS[map_index][scenario_index][2:4].cpu().numpy()

    def replace_steering(controller, inputs, output):
        mode, steering, memory = output
        command = teacher.command(rover, inputs[0], target, map_index, bool(mode.item() > 0))
        return mode, torch.full_like(steering, command), memory

    hook = rover.Control.register_forward_hook(replace_steering)
    try:
        with torch.no_grad():
            result = udp.run_single_scenario(rover, map_index, scenario_index, recording)
    finally:
        hook.remove()
    return result, teacher.stats
