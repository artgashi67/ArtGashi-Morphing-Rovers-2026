"""Explain an existing mask trial using saved routes, without driving a rover.

Compare actual travel, then score both designs on the SAME baseline terrain.
Reconstruct a few teacher decisions at identical recorded states to distinguish
current movement changes from changes in the four-step forecast.
"""

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

SEARCHES = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SEARCHES), str(SEARCHES / "predictive")]
from _paths import MASK_RESULTS, TEACHER_RESULTS
from terrain_lookahead_teacher import choose_turn
from morphing_udp import (MAX_DA, MAX_DV, MODE_COOLDOWN, Rover,
                          SCENARIO_POSITIONS, minimal_angle_diff, udp, velocity_function)

DEFAULT_STUDY = MASK_RESULTS / "map4_aggressive_mask3_20261106_115147_211420Z"


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def route_arrays(route):
    position = np.column_stack([route["x"], route["y"]]).astype(float)
    heading = np.radians(np.asarray(route["direction"], dtype=float))
    mode = np.asarray(route["mode"], dtype=int)
    speed = np.asarray(route["mode_efficiency"], dtype=float)[1:]
    movement = np.linalg.norm(np.diff(position, axis=0), axis=1)
    assert len(position) == len(heading) == len(mode) == len(speed)+1
    assert np.max(np.abs(movement-MAX_DV*speed)) < .001
    command = np.diff(heading)/MAX_DA
    assert np.max(np.abs(command)) <= 1.00001
    return {"position": position, "heading": heading, "mode": mode,
            "speed": speed, "movement": movement, "command": command}


def first_step(values, threshold):
    indices = np.flatnonzero(np.asarray(values) > threshold)
    return int(indices[0]+1) if len(indices) else None


def cooldown_before(route, index):
    cooldown = 0
    for i in range(index):
        if route["mode"][i+1] != route["mode"][i]:
            assert cooldown == 0
            cooldown = MODE_COOLDOWN+1
        cooldown = max(0, cooldown-1)
    return cooldown


def compare_routes(before, after, target):
    common = min(len(before["command"]), len(after["command"]))
    a, b = before["position"], after["position"]
    separation = np.linalg.norm(a[:common+1]-b[:common+1], axis=1)
    first_position_index = np.flatnonzero(separation > .0001)
    return {
        "baseline_steps": len(before["command"]), "trial_steps": len(after["command"]),
        "baseline_path_length": float(before["movement"].sum()),
        "trial_path_length": float(after["movement"].sum()),
        "baseline_mean_speed_factor": float(before["speed"].mean()),
        "trial_mean_speed_factor": float(after["speed"].mean()),
        "baseline_final_distance": float(np.linalg.norm(a[-1]-target)),
        "trial_final_distance": float(np.linalg.norm(b[-1]-target)),
        "first_different_steering_step": first_step(np.abs(before["command"][:common]-after["command"][:common]), .00001),
        "first_different_speed_step": first_step(np.abs(before["speed"][:common]-after["speed"][:common]), .000001),
        "first_different_movement_mode_step": first_step(before["mode"][:common] != after["mode"][:common], 0),
        # Position index 0 is the start, index 1 is after movement step 1.
        "first_separated_position_after_step": int(first_position_index[0]) if len(first_position_index) else None,
    }


def fixed_baseline_patches(candidate, trial, arrays, m, s, changed_mask):
    """Hold positions, headings, and active modes fixed; change only the design."""
    original_rover, trial_rover = Rover(candidate.copy()), Rover(trial.copy())
    rows = []
    for i, position in enumerate(arrays["position"][:-1]):
        _, patch = udp.env.extract_local_view(position, float(arrays["heading"][i]), m)
        old = np.array([float(velocity_function(mask, patch)) for mask in original_rover.form_masks])
        new = np.array([float(velocity_function(mask, patch)) for mask in trial_rover.form_masks])
        active = int(arrays["mode"][i])
        assert abs(old[active]-arrays["speed"][i]) < .00001
        rows.append({"map": m+1, "scenario": s+1, "step": i+1,
                     "movement_mode": active, "baseline_active_speed": float(old[active]),
                     "trial_speed_if_same_mode_and_patch": float(new[active]),
                     "active_speed_difference": float(new[active]-old[active]),
                     "original_changed_mask_speed": float(old[changed_mask]),
                     "trial_changed_mask_speed": float(new[changed_mask]),
                     "baseline_best_mode": int(old.argmax()), "trial_best_mode": int(new.argmax()),
                     "baseline_best_speed": float(old.max()), "trial_best_speed": float(new.max())})
    return rows


def probe_teacher(candidate, trial, route, m, s, indices):
    """Replay only NN calls at recorded states; never update/move a real rover."""
    rover = Rover(candidate.copy())
    other = Rover(trial.copy())
    target = SCENARIO_POSITIONS[m][s][2:4].numpy()
    original_distance = float(np.linalg.norm(target-route["position"][0]))
    memory, probes = torch.zeros(40), []
    for i in range(max(indices)+1):
        position, heading = route["position"][i], float(route["heading"][i])
        mode, cooldown = int(route["mode"][i]), cooldown_before(route, i)
        landscape, patch = udp.env.extract_local_view(position, heading, m)
        vector = target-position
        error = float(minimal_angle_diff(np.arctan2(vector[1], vector[0]), heading))
        previous_speed = float(route["speed"][i-1]) if i else 0.0
        state = torch.tensor([previous_speed, cooldown/MODE_COOLDOWN, error/np.pi,
                              np.linalg.norm(vector)/original_distance, heading/(2*np.pi)]
                             + np.eye(4)[mode].tolist(), dtype=torch.float32)
        mode_command, _, memory = rover.Control(landscape, state, memory)
        if i not in indices:
            continue
        requested = bool(mode_command.item() > 0)
        for body in (rover, other):
            body.position = torch.tensor(position, dtype=torch.float32)
            body.angle, body.current_mode, body.cooldown = heading, mode, cooldown
        original_command = choose_turn(rover, landscape, target, m, requested, 4)
        trial_command = choose_turn(other, landscape, target, m, requested, 4)
        command_error = abs(original_command-route["command"][i])
        assert command_error < .0001, f"Baseline teacher reconstruction mismatch at step {i+1}: {command_error}"
        old_speed = float(velocity_function(rover.form_masks[mode], patch))
        new_speed = float(velocity_function(other.form_masks[mode], patch))
        direction = np.array([np.cos(heading), np.sin(heading)])
        old_move, new_move = MAX_DV*old_speed*direction, MAX_DV*new_speed*direction
        probes.append({"step": i+1, "position": position.tolist(), "heading_degrees": float(np.degrees(heading)),
                       "movement_mode": mode, "cooldown": cooldown, "morph_requested": requested,
                       "original_speed": old_speed, "trial_speed_same_state": new_speed,
                       "original_movement": old_move.tolist(), "trial_movement_same_state": new_move.tolist(),
                       "original_remaining_vector": (vector-old_move).tolist(),
                       "trial_remaining_vector_same_state": (vector-new_move).tolist(),
                       "original_teacher_command": original_command, "trial_teacher_command_same_state": trial_command,
                       "recorded_original_command": float(route["command"][i]),
                       "teacher_reconstruction_error": command_error})
    return probes


def plot_diagnostic(output, original_routes, trial_routes, before, after, rows, metrics, m, s):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(17, 9), layout="constrained")
    for ax, routes, name in [(axes[0,0], original_routes, "Original masks"), (axes[0,1], trial_routes, "Changed mask")]:
        udp._plot_trajectory_of_single_scenario(m, s, ax, routes)
        ax.set_xlim(min(min(before["position"][:,0]), min(after["position"][:,0]))-15,
                    max(max(before["position"][:,0]), max(after["position"][:,0]))+15)
        ax.set_ylim(min(min(before["position"][:,1]), min(after["position"][:,1]))-15,
                    max(max(before["position"][:,1]), max(after["position"][:,1]))+15)
        ax.set_title(name)
    target = SCENARIO_POSITIONS[m][s][2:4].numpy()
    for route, name in [(before, "Original"), (after, "Changed")]:
        step = np.arange(1, len(route["speed"])+1)
        axes[0,2].plot(step, route["speed"], label=name)
        axes[1,0].plot(np.arange(len(route["position"])), np.linalg.norm(route["position"]-target, axis=1), label=name)
        axes[1,1].plot(step, route["command"]*45, label=name)
    axes[0,2].set(title="Actual speed on each design's own route", ylabel="Speed factor", ylim=(0,1.05))
    axes[1,0].set(title="Actual distance to target", ylabel="Distance", xlabel="Completed movement steps")
    axes[1,1].set(title="Actual commanded turn", ylabel="Degrees", xlabel="Movement step")
    step = [r["step"] for r in rows]
    axes[1,2].plot(step, [r["baseline_active_speed"] for r in rows], label="Original")
    axes[1,2].plot(step, [r["trial_speed_if_same_mode_and_patch"] for r in rows], label="Changed mask")
    axes[1,2].set(title="Same baseline positions, headings, and modes\nHypothetical speed only; not another journey", ylabel="Speed factor", xlabel="Baseline movement step", ylim=(0,1.05))
    event = metrics["first_different_steering_step"]
    for ax in [axes[0,2], axes[1,0], axes[1,1], axes[1,2]]:
        if event:
            ax.axvline(event, color="grey", linestyle=":", label="First different turn")
        ax.legend(fontsize=8)
        ax.grid(alpha=.2)
    fig.suptitle(f"Saved teacher journeys: Map {m+1}, Scenario {s+1}\n"
                 f"{metrics['baseline_steps']} -> {metrics['trial_steps']} steps | no new rover journeys simulated")
    fig.savefig(output / "mask_route_diagnostic.png", dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=DEFAULT_STUDY)
    parser.add_argument("--blend", type=int, choices=[25,50,100], default=25)
    parser.add_argument("--map", type=int, choices=range(1,7), default=4)
    parser.add_argument("--scenario", type=int, choices=range(1,6), default=2)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    start = perf_counter()
    torch.set_num_threads(1)
    meta = json.loads((args.study / "summary.json").read_text())
    if (meta["torch_version"], meta["numpy_version"]) != (str(torch.__version__), np.__version__):
        raise ValueError("Use the original study's Torch/NumPy versions for numerical replay.")
    original = np.load(args.study / "starting_teacher_candidate.npy", allow_pickle=False)
    trial_folder = args.study / f"blend_{args.blend}"
    trial = np.load(trial_folder / "candidate.npy", allow_pickle=False)
    changed_mask = int(meta["mask_index"])
    first, last = 121*changed_mask, 121*(changed_mask+1)
    assert np.array_equal(original[:first], trial[:first]) and np.array_equal(original[last:], trial[last:])
    assert not np.array_equal(original[first:last], trial[first:last])
    original_routes = json.loads((args.study / "baseline/teacher_routes.json").read_text())
    trial_routes = json.loads((trial_folder / "teacher_routes.json").read_text())
    scores = {}
    for label, path in [("baseline", args.study / "baseline/teacher.csv"), ("trial", trial_folder / "teacher.csv")]:
        with path.open(newline="", encoding="utf-8") as handle:
            scores[label] = {(int(r["map"]), int(r["scenario"])): float(r["fitness"]) for r in csv.DictReader(handle)}
        assert len(scores[label]) == 30
    output = args.output or TEACHER_RESULTS / ("mask_route_changes_"+datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%fZ"))
    output.mkdir(parents=True, exist_ok=False)
    print("Analyzing 30 saved route pairs; no new rover journeys...", flush=True)
    summaries, fixed_rows = [], []
    m, s = args.map-1, args.scenario-1
    with torch.no_grad():
        for mi in range(6):
            for si in range(5):
                before = route_arrays(original_routes[mi][si])
                after = route_arrays(trial_routes[mi][si])
                target = SCENARIO_POSITIONS[mi][si][2:4].numpy()
                metrics = compare_routes(before, after, target)
                patches = fixed_baseline_patches(original, trial, before, mi, si, changed_mask)
                fixed_rows.extend(patches)
                row = {"map": mi+1, "scenario": si+1,
                       "baseline_fitness": scores["baseline"][(mi+1,si+1)],
                       "trial_fitness": scores["trial"][(mi+1,si+1)], **metrics}
                row["fitness_difference"] = row["trial_fitness"]-row["baseline_fitness"]
                row["same_state_active_speed_gains"] = sum(r["active_speed_difference"] > 1e-6 for r in patches)
                row["same_state_active_speed_losses"] = sum(r["active_speed_difference"] < -1e-6 for r in patches)
                summaries.append(row)
                if (mi,si) == (m,s):
                    selected_before, selected_after, selected_metrics, selected_rows = before, after, row, patches
        indices = {0, min(33, len(selected_before["speed"])-1)}
        for key in ["first_different_steering_step", "first_different_speed_step", "first_different_movement_mode_step"]:
            if selected_metrics[key] is not None:
                indices.add(selected_metrics[key]-1)
        probes = probe_teacher(original, trial, selected_before, m, s, indices)
    write_csv(output / "scenario_comparison.csv", summaries)
    write_csv(output / "same_baseline_patches.csv", fixed_rows)
    timeline = []
    for i in range(max(len(selected_before["speed"]), len(selected_after["speed"]))):
        row = {"step": i+1}
        for name, route in [("baseline", selected_before), ("trial", selected_after)]:
            present = i < len(route["speed"])
            row.update({name+"_"+key: value if present else None for key, value in {
                "x": float(route["position"][i,0]) if present else None,
                "y": float(route["position"][i,1]) if present else None,
                "heading_degrees": float(np.degrees(route["heading"][i])) if present else None,
                "movement_mode": int(route["mode"][i]) if present else None,
                "speed_factor": float(route["speed"][i]) if present else None,
                "turn_degrees": float(route["command"][i]*45) if present else None,
            }.items()})
        timeline.append(row)
    write_csv(output / "selected_actual_steps.csv", timeline)
    (output / "same_state_teacher_probes.json").write_text(json.dumps(probes, indent=2), encoding="utf-8")
    affected = [r for r in fixed_rows if r["movement_mode"] == changed_mask]
    summary = {"study": str(args.study.resolve()), "mask_index": changed_mask, "blend_percent": args.blend,
               "selected_scenario": selected_metrics,
               "scenarios_improved": sum(r["fitness_difference"] < -1e-6 for r in summaries),
               "scenarios_worsened": sum(r["fitness_difference"] > 1e-6 for r in summaries),
               "scenarios_unchanged": sum(abs(r["fitness_difference"]) <= 1e-6 for r in summaries),
               "baseline_fitness": float(np.mean([r["baseline_fitness"] for r in summaries])),
               "trial_fitness": float(np.mean([r["trial_fitness"] for r in summaries])),
               "same_state_active_speed_gains": sum(r["active_speed_difference"] > 1e-6 for r in fixed_rows),
               "same_state_active_speed_losses": sum(r["active_speed_difference"] < -1e-6 for r in fixed_rows),
               "same_state_active_speed_unchanged": sum(abs(r["active_speed_difference"]) <= 1e-6 for r in fixed_rows),
               "original_mean_speed_when_changed_mask_active": float(np.mean([r["baseline_active_speed"] for r in affected])) if affected else None,
               "trial_mean_speed_at_those_same_states": float(np.mean([r["trial_speed_if_same_mode_and_patch"] for r in affected])) if affected else None,
               "same_patch_best_mode_changes": sum(r["baseline_best_mode"] != r["trial_best_mode"] for r in fixed_rows),
               "worst_scenarios": sorted(summaries, key=lambda r:r["fitness_difference"], reverse=True)[:3],
               "same_state_probes": probes, "new_rover_journeys": 0,
               "verification": {"only_selected_mask_changes": True, "all_30_route_pairs_pass_movement_and_turn_checks": True,
                                "all_baseline_active_speeds_reconstructed": True,
                                "maximum_teacher_reconstruction_error": max(p["teacher_reconstruction_error"] for p in probes)},
               "torch_version": str(torch.__version__), "numpy_version": np.__version__,
               "note": "Own-route averages describe different visited terrain. Fixed-patch speeds isolate the design "
                       "change but hold modes/positions fixed and are not recoverable time or mission scores. "
                       "Teacher probes hold the baseline state and morph request fixed, including a previous-speed "
                       "state input. The four-step forecast is approximate. Saved full mission scores remain authoritative."}
    plot_diagnostic(output, original_routes, trial_routes, selected_before, selected_after, selected_rows, selected_metrics, m, s)
    summary["seconds"] = perf_counter()-start
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved full fitness: {summary['baseline_fitness']:.6f} -> {summary['trial_fitness']:.6f} (lower is better)", flush=True)
    print(f"Scenarios: {summary['scenarios_improved']} improve, {summary['scenarios_worsened']} worsen, "
          f"{summary['scenarios_unchanged']} unchanged", flush=True)
    print(f"Same baseline states: {summary['same_state_active_speed_gains']} speed gains, "
          f"{summary['same_state_active_speed_losses']} losses, "
          f"{summary['same_state_active_speed_unchanged']} unchanged", flush=True)
    print(f"Map {m+1}, Scenario {s+1}: {selected_metrics['baseline_steps']} -> {selected_metrics['trial_steps']} steps; "
          f"path length {selected_metrics['baseline_path_length']:.2f} -> {selected_metrics['trial_path_length']:.2f}", flush=True)
    event = selected_metrics["first_different_steering_step"]
    if event:
        i = event-1
        print(f"First different turn at step {event}: "
              f"{selected_before['command'][i]*45:+.4f} -> {selected_after['command'][i]*45:+.4f} degrees; "
              f"movement modes {selected_before['mode'][i]}/{selected_after['mode'][i]}", flush=True)
    print(f"New rover journeys: 0 | Analysis time: {summary['seconds']:.2f} seconds", flush=True)
    print("Full report:", output / "summary.json", flush=True)
    print("Plot:", output / "mask_route_diagnostic.png", flush=True)
    if sys.platform == "win32":
        import winsound
        winsound.MessageBeep()


if __name__ == "__main__":
    main()
