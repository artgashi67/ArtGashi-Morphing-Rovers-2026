"""Explain slow steps on one unchanged four-step-teacher journey.

Default: Map 4, Scenario 2. Every form is scored on the same terrain patch
and heading. This records evidence; it does not optimize masks or weights.
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

SEARCHES = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SEARCHES), str(SEARCHES / "masks")]
from _paths import MASK_RESULTS, TEACHER_RESULTS
from inspect_teacher_masks import record_scenario, write_csv
from morphing_udp import MAX_DV, MODE_COOLDOWN, Record, Rover, SCENARIO_POSITIONS, udp

REFERENCE = MASK_RESULTS / "mask2_lookahead_updates_20261105_171752_582126Z"


def describe_steps(rows, recording, rover, map_index, scenario_index, slow_threshold, gap_threshold):
    route = recording[map_index][scenario_index]
    positions = np.column_stack([route["x"], route["y"]])
    movement = np.linalg.norm(np.diff(positions, axis=0), axis=1)
    assert len(movement) == len(rows)
    target = SCENARIO_POSITIONS[map_index][scenario_index][2:4].numpy()
    distance = np.linalg.norm(positions - target, axis=1)

    for i, row in enumerate(rows):
        active = row["movement_mode"]
        best = row["best_mode_first_on_tie"]
        cooldown = row["cooldown_before_command"]
        requested = row["morph_requested"]
        # Reconstruct the real switch rule to check our pre/post-step alignment.
        next_mode = best if cooldown == 0 and requested else active
        next_cooldown = MODE_COOLDOWN + 1 if next_mode != active else cooldown
        next_cooldown = max(0, next_cooldown - 1)
        assert next_mode == route["mode"][i + 1]
        actual_cooldown = rows[i + 1]["cooldown_before_command"] if i + 1 < len(rows) else int(rover.cooldown)
        assert next_cooldown == actual_cooldown
        assert abs(movement[i] - MAX_DV * row["active_speed_factor"]) < 0.001

        row["movement_distance"] = float(movement[i])
        row["distance_after_step"] = float(distance[i + 1])
        row["progress_toward_target"] = float(distance[i] - distance[i + 1])
        row["mode_after_command"] = next_mode
        row["cooldown_after_command"] = next_cooldown
        row["switched_mode"] = next_mode != active
        row["slow_step"] = row["active_speed_factor"] < slow_threshold
        row["all_masks_slow_at_this_heading"] = row["best_speed_factor"] < slow_threshold

        # Exclusive categories for slow steps. All-mask weakness can ALSO have
        # a speed gap; the independent gap column below retains that information.
        if not row["slow_step"]:
            reason = "not_slow"
        elif row["all_masks_slow_at_this_heading"]:
            reason = "all_masks_slow"
        elif cooldown > 0:
            reason = "faster_mask_available_but_cooldown"
        elif requested:
            reason = "switch_now_but_movement_uses_old_mode"
        else:
            reason = "faster_mask_available_but_no_request"
        row["slow_step_category"] = reason

        # Applies to ALL steps, including ones where every mask is slow.
        gap_reason = "no_gap_above_threshold"
        if row["available_speed_gap"] > gap_threshold:
            if cooldown > 0:
                gap_reason = "cooldown"
            elif requested:
                gap_reason = "switch_after_speed_measurement"
            else:
                gap_reason = "no_morph_request"
        row["speed_gap_category"] = gap_reason
    return positions, movement


def plot_diagnostic(output, rows, recording, map_index, scenario_index, threshold):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps = np.array([r["step"] for r in rows])
    fig, axes = plt.subplots(2, 2, figsize=(15, 9), layout="constrained")
    route_ax, speed_ax, mode_ax, cooldown_ax = axes.flat
    udp._plot_trajectory_of_single_scenario(map_index, scenario_index, route_ax, recording)
    x, y = np.array([r["x"] for r in rows]), np.array([r["y"] for r in rows])
    dots = route_ax.scatter(x, y, c=[r["active_speed_factor"] for r in rows],
                            cmap="viridis", vmin=0, vmax=1, s=24, zorder=3)
    route = recording[map_index][scenario_index]
    route_ax.set_xlim(min(route["x"]) - 35, max(route["x"]) + 35)
    route_ax.set_ylim(min(route["y"]) - 35, max(route["y"]) + 35)
    route_ax.set_title("Actual route, coloured by movement speed factor")
    fig.colorbar(dots, ax=route_ax, label="Active speed factor", shrink=0.8)

    for mode in range(4):
        speed_ax.plot(steps, [r[f"mode_{mode}_speed_factor"] for r in rows],
                      label=f"Mask {mode}", alpha=0.65, linewidth=1)
    speed_ax.plot(steps, [r["active_speed_factor"] for r in rows],
                  color="black", label="Active for movement", linewidth=2)
    speed_ax.axhline(threshold, color="grey", linestyle="--", label="Slow cutoff")
    speed_ax.set(title="All four masks on each actual patch and heading", ylabel="Speed factor", ylim=(0, 1.05))
    speed_ax.legend(fontsize=8, ncol=3)

    mode_ax.step(steps, [r["movement_mode"] for r in rows], where="mid", label="Active before switch")
    mode_ax.step(steps, [r["best_mode_first_on_tie"] for r in rows], where="mid",
                 label="Best on this patch", linestyle="--", alpha=0.75)
    mode_ax.set(title="Movement mode versus best available mode", ylabel="Mode ID", yticks=range(4))
    mode_ax.legend(fontsize=9)

    cooldown_ax.step(steps, [r["cooldown_before_command"] for r in rows], where="mid", label="Cooldown before command")
    switches = [r["step"] for r in rows if r["switched_mode"]]
    cooldown_ax.scatter(switches, np.zeros(len(switches)), marker="^", color="green", label="Switch accepted")
    no_request = [r["step"] for r in rows if not r["morph_requested"]]
    cooldown_ax.scatter(no_request, np.full(len(no_request), -0.5), marker="x", color="red", label="No morph request")
    cooldown_ax.set(title="Cooldown and neural-network morph requests", ylabel="Cooldown steps remaining", ylim=(-1, 9))
    cooldown_ax.legend(fontsize=8)
    for ax in [speed_ax, mode_ax, cooldown_ax]:
        ax.set_xlabel("Movement step (1-based)")
        ax.grid(alpha=0.2)
    fig.suptitle(f"Four-step teacher | Map {map_index + 1}, Scenario {scenario_index + 1}")
    fig.savefig(output / "mode_diagnostic.png", dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", type=int, default=4, help="Map number, 1 to 6.")
    parser.add_argument("--scenario", type=int, default=2, help="Scenario number, 1 to 5.")
    parser.add_argument("--candidate", type=Path, default=REFERENCE / "best_teacher_candidate.npy")
    parser.add_argument("--slow-threshold", type=float, default=0.5)
    parser.add_argument("--gap-threshold", type=float, default=0.05)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not (1 <= args.map <= 6 and 1 <= args.scenario <= 5):
        parser.error("Use map 1 to 6 and scenario 1 to 5.")
    if not (0 < args.slow_threshold <= 1 and 0 <= args.gap_threshold <= 1):
        parser.error("Slow threshold must be in (0,1]; gap threshold in [0,1].")
    start = perf_counter()
    torch.set_num_threads(1)
    candidate = np.load(args.candidate, allow_pickle=False)
    rover = Rover(candidate.copy())
    m, s = args.map - 1, args.scenario - 1
    output = args.output or TEACHER_RESULTS / ("scenario_modes_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%fZ"))
    output.mkdir(parents=True, exist_ok=False)
    patches, factors, rows, recording = [], [], [], Record()
    print(f"Recording unchanged four-step teacher: Map {args.map}, Scenario {args.scenario}...", flush=True)
    result = record_scenario(rover, m, s, patches, factors, rows, "lookahead", 4, recording)
    positions, movement = describe_steps(rows, recording, rover, m, s, args.slow_threshold, args.gap_threshold)
    assert np.array_equal(candidate, np.asarray(rover.chromosome)), "Diagnostic changed the design"
    categories = sorted({r["slow_step_category"] for r in rows})
    gap_categories = sorted({r["speed_gap_category"] for r in rows})
    summary = {
        **result, "teacher": "four-step lookahead", "source_candidate": str(args.candidate.resolve()),
        "slow_threshold": args.slow_threshold, "gap_threshold": args.gap_threshold,
        "mean_active_speed_factor": float(np.mean([r["active_speed_factor"] for r in rows])),
        "mean_best_available_speed_factor": float(np.mean([r["best_speed_factor"] for r in rows])),
        "slow_steps": sum(r["slow_step"] for r in rows),
        "all_masks_slow_steps": sum(r["all_masks_slow_at_this_heading"] for r in rows),
        "slow_step_categories": {c: sum(r["slow_step_category"] == c for r in rows) for c in categories},
        "speed_gap_categories_all_steps": {c: sum(r["speed_gap_category"] == c for r in rows) for c in gap_categories},
        "morph_requests": sum(r["morph_requested"] for r in rows),
        "accepted_switches": sum(r["switched_mode"] for r in rows),
        "path_length": float(movement.sum()),
        "start_distance": rows[0]["distance_to_target"],
        "average_movement_distance": float(movement.mean()),
        "verification": {"candidate_unchanged": True, "movement_matches_pre_switch_speed": True,
                         "mode_and_cooldown_transitions_match_simulator": True},
        "torch_version": str(torch.__version__), "numpy_version": np.__version__,
        "note": "Descriptive diagnostic on the actual route, not an intervention. Best speed is measured at the "
                "same position and heading, ignoring whether switching is currently legal. Movement uses the old mode "
                "even on a switching step. Counts are not recoverable-time estimates. No weights or masks changed.",
    }
    np.save(output / "source_candidate.npy", candidate)
    np.savez_compressed(output / "terrain_patches.npz", patches=np.stack(patches), speed_factors=np.stack(factors))
    write_csv(output / "steps.csv", rows)
    (output / "routes.json").write_text(json.dumps(recording.data, default=lambda v: v.item()), encoding="utf-8")
    plot_diagnostic(output, rows, recording, m, s, args.slow_threshold)
    summary["minutes"] = (perf_counter() - start) / 60
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    print("Results:", output, flush=True)
    if sys.platform == "win32":
        import winsound
        winsound.MessageBeep()


if __name__ == "__main__":
    main()
