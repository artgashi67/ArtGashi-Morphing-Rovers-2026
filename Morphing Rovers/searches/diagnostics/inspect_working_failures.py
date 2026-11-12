"""Inspect saved failures of the selected working rover without new journeys.

Rank failed cases by closest approach, choose the nearest miss by default, and
compare a cached NN that succeeds on that same case. Geometric turn suggestions
are computed on recorded states only; no suggestions are executed or trained.
"""

import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

SEARCHES = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SEARCHES), str(SEARCHES / "predictive")]
import train_four_step_steering as original
from _paths import ROOT, WORKING_BASELINE, PREDICTIVE_RESULTS
from compare_all_mask_blends import fingerprint, read_scores
from diagnose_lost_sample import describe
from test_merged_sigmoid_scales import verify_routes
from morphing_udp import (udp, SCENARIO_POSITIONS, SAMPLE_RADIUS, MAX_DV,
                          MAX_DA, MIN_BORDER_DISTANCE, SIM_TIME_STEPS)

COMPARISON = PREDICTIVE_RESULTS / "conv2_scales_20261111_183444_494354Z"
NEAR_DISTANCE = 4 * MAX_DV


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def wrap(angle):
    return (angle + np.pi) % (2*np.pi) - np.pi


def analyze(route, m, s, score):
    target = SCENARIO_POSITIONS[m][s][2:4].numpy().astype(float)
    position = np.column_stack([route["x"], route["y"]])
    distance = np.linalg.norm(position-target, axis=1)
    move = np.diff(position, axis=0)
    length = np.linalg.norm(move, axis=1)
    heading = np.radians(np.asarray(route["direction"], dtype=float))
    speed = np.asarray(route["mode_efficiency"][1:], dtype=float)
    assert len(length) == len(speed)
    expected = MAX_DV*speed[:, None]*np.column_stack([np.cos(heading[:-1]), np.sin(heading[:-1])])
    motion_error = float(np.max(abs(expected-move)))
    assert motion_error < .001
    executed_turn = np.diff(heading)
    assert np.max(abs(executed_turn)) <= MAX_DA + 1e-5
    # Movement uses the OLD heading. Aim toward the sample from the position
    # reached by that movement, before considering the next movement.
    remaining = target-position[1:]
    bearing_after_move = np.arctan2(remaining[:, 1], remaining[:, 0])
    desired_turn = np.clip(wrap(bearing_after_move-heading[:-1]), -MAX_DA, MAX_DA)
    error_after_turn = wrap(bearing_after_move-heading[1:])
    height, width = udp.env.heightmap_sizes[m]
    x, y = position[-1]
    in_bounds = bool(MIN_BORDER_DISTANCE <= x <= width-MIN_BORDER_DISTANCE and
                     MIN_BORDER_DISTANCE <= y <= height-MIN_BORDER_DISTANCE)
    reason = "out_of_bounds" if not in_bounds else ("collected" if score["collected"] else "time_limit")
    if reason == "time_limit":
        assert len(move) == SIM_TIME_STEPS
    metrics = {"map": m+1, "scenario": s+1, **score, **describe(route, target),
               "stop_reason": reason, "initial_distance": float(distance[0]),
               "mean_movement_distance": float(length.mean()),
               "steps_after_closest": int(len(move)-distance.argmin()),
               "motion_reconstruction_maximum_error": motion_error,
               "maximum_abs_turn_degrees": float(np.degrees(abs(executed_turn)).max())}
    near = np.flatnonzero(distance <= NEAR_DISTANCE)
    metrics["endpoints_within_44"] = int(len(near))
    if len(near):
        first = int(near[0])
        around_target = np.unwrap(np.arctan2(position[first:, 1]-target[1], position[first:, 0]-target[0]))
        metrics.update(first_within_44_after_step=first, steps_from_first_near_to_stop=len(move)-first,
                       path_length_after_first_near=float(length[first:].sum()),
                       mean_speed_after_first_near=float(speed[first:].mean()) if first < len(move) else None,
                       net_angular_winding_after_first_near=float((around_target[-1]-around_target[0])/(2*np.pi)))
    details = [{"step": i+1, "distance_before": float(distance[i]), "distance_after": float(distance[i+1]),
                "speed_factor": float(speed[i]), "movement_distance": float(length[i]),
                "progress_toward_target": float(distance[i]-distance[i+1]),
                "mode_for_movement": int(route["mode"][i]),
                "executed_turn_degrees": float(np.degrees(executed_turn[i])),
                "direct_aim_after_move_suggestion_degrees": float(np.degrees(desired_turn[i])),
                "heading_error_after_move_and_turn_degrees": float(np.degrees(error_after_turn[i]))}
               for i in range(len(move))]
    return metrics, details


def plot(output, m, s, working_routes, other_routes, metrics, other_metrics, details):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    target = SCENARIO_POSITIONS[m][s][2:4].numpy()
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), layout="constrained")
    styles = [(working_routes, "Working 0.95: missed", "tab:orange"),
              (other_routes, "conv2 x1.1: collected in this case", "tab:blue")]
    for ax in axes[0, :2]:
        ax.imshow(udp.env.heightmaps[m].flip(0), origin="lower", cmap="terrain")
        for routes, label, color in styles:
            r = routes[m][s]
            ax.plot(r["x"], r["y"], label=label, color=color, linewidth=1.4)
            ax.scatter(r["x"][-1], r["y"][-1], color=color, s=30, zorder=5)
        ax.scatter(*SCENARIO_POSITIONS[m][s][:2].numpy(), color="black", marker="s", s=30, label="Start")
        ax.scatter(*target, color="red", marker="+", s=65, zorder=5, label="Sample")
        ax.add_patch(Circle(target, SAMPLE_RADIUS, fill=False, color="red", linewidth=1.5))
        ax.set_aspect("equal")
    axes[0, 0].set(title="Saved paths: same masks, different controller", xlabel="Map x", ylabel="Map y")
    axes[0, 0].legend(fontsize=7)
    axes[0, 1].set(xlim=(target[0]-85, target[0]+85), ylim=(target[1]-85, target[1]+85), title="Near the sample: red circle has radius 6")
    closest = metrics["closest_after_step"]
    for routes, label, color in styles:
        r = routes[m][s]
        position = np.column_stack([r["x"], r["y"]])
        distance = np.linalg.norm(position-target, axis=1)
        axes[0, 2].plot(range(len(distance)), distance, label=label, color=color)
        axes[1, 0].plot(range(1, len(r["x"])), r["mode_efficiency"][1:], label=label, color=color, alpha=.8)
    axes[0, 2].axhline(SAMPLE_RADIUS, color="red", linestyle="--", label="Collection radius")
    axes[0, 2].axvline(closest, color="black", linestyle=":", label="Working closest approach")
    axes[0, 2].set(title="Distance to sample", xlabel="Completed movement steps", ylabel="Distance")
    axes[0, 2].legend(fontsize=7)
    axes[1, 0].set(title="Actual speed factors", xlabel="Movement step", ylabel="Speed factor", ylim=(0, 1.02))
    axes[1, 0].legend(fontsize=7)
    steps = [r["step"] for r in details]
    axes[1, 1].plot(steps, [r["heading_error_after_move_and_turn_degrees"] for r in details], color="tab:orange")
    axes[1, 1].axhline(0, color="black", linewidth=.8)
    axes[1, 1].set(title="Working rover: remaining heading error", xlabel="Movement step", ylabel="Signed error after move and turn (degrees)")
    axes[1, 2].plot(steps, [r["executed_turn_degrees"] for r in details], label="Executed NN turn", color="tab:orange")
    axes[1, 2].plot(steps, [r["direct_aim_after_move_suggestion_degrees"] for r in details], label="Direct geometric suggestion (not executed)", color="black", linestyle="--", alpha=.7)
    axes[1, 2].set(title="Working rover: turns around the nearest miss", xlabel="Movement step", ylabel="Turn (degrees)", ylim=(-48, 48))
    axes[1, 2].legend(fontsize=7)
    for ax in axes[1, 1:]:
        ax.set_xlim(max(1, closest-40), min(metrics["movement_steps"], closest+65))
        ax.axvline(closest, color="grey", linestyle=":")
    for ax in [axes[0, 2], *axes[1]]:
        ax.grid(alpha=.2)
    fig.suptitle(f"Map {m+1}, Scenario {s+1}: inspect an existing failed journey\n"
                 f"Working closest {metrics['closest_endpoint_distance']:.2f}, final {metrics['final_distance']:.2f}; "
                 f"comparison collects after {other_metrics['movement_steps']} movements. No new journeys or parameter changes.")
    fig.savefig(output / "working_failure.png", dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    start = perf_counter()
    torch.set_num_threads(1)
    candidate = np.load(WORKING_BASELINE, allow_pickle=False)
    metadata = json.loads(WORKING_BASELINE.with_suffix(".json").read_text())
    identity = original.identity(candidate)
    assert identity["candidate_fingerprint"] == metadata["candidate_fingerprint"]
    assert hashlib.sha256(WORKING_BASELINE.read_bytes()).hexdigest() == metadata["file_sha256"]
    assert all(metadata["settings"][k] == v for k, v in identity.items() if k != "candidate_fingerprint")
    working_routes = json.loads((ROOT / metadata["routes"]).read_text())
    scores = read_scores(ROOT / metadata["scores"])
    route_checks = verify_routes(scores, ROOT / metadata["routes"])
    all_metrics, detail_cache = [], {}
    for score in scores:
        m, s = score["map"]-1, score["scenario"]-1
        case_score = {k: score[k] for k in ("fitness", "collected")}
        metrics, details = analyze(working_routes[m][s], m, s, case_score)
        all_metrics.append(metrics)
        detail_cache[(m, s)] = details
    failed = sorted([r for r in all_metrics if not r["collected"]], key=lambda r: r["closest_endpoint_distance"])
    assert len(failed) == 10
    selected = failed[0]
    m, s = selected["map"]-1, selected["scenario"]-1
    comparison_candidate = np.load(COMPARISON / "conv2_1.1/candidate.npy", allow_pickle=False)
    comparison_settings = json.loads((COMPARISON / "settings.json").read_text())
    assert all(comparison_settings[k] == v for k, v in identity.items())
    other_scores = read_scores(COMPARISON / "conv2_1.1/network.csv")
    other_score = next(r for r in other_scores if (r["map"], r["scenario"]) == (m+1, s+1))
    assert other_score["collected"], "The chosen comparison does not collect the closest failed case"
    other_routes = json.loads((COMPARISON / "conv2_1.1/network_routes.json").read_text())
    other_checks = verify_routes(other_scores, COMPARISON / "conv2_1.1/network_routes.json")
    comparison_metrics, comparison_details = analyze(other_routes[m][s], m, s, {k: other_score[k] for k in ("fitness", "collected")})
    assert np.array_equal(candidate[:484], comparison_candidate[:484])
    assert np.array_equal(candidate[-7:], comparison_candidate[-7:])
    output = args.output or PREDICTIVE_RESULTS / ("working_failure_"+datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%fZ"))
    output.mkdir(parents=True, exist_ok=False)
    original.write_csv(output / "failed_cases.csv", failed)
    original.write_csv(output / "working_steps.csv", detail_cache[(m, s)])
    original.write_csv(output / "comparison_steps.csv", comparison_details)
    plot(output, m, s, working_routes, other_routes, selected, comparison_metrics, detail_cache[(m, s)])
    summary = {"source_identity": identity, "selected_case": selected, "same_case_successful_NN": comparison_metrics,
               "selection": "Closest endpoint among the ten cached failed working-rover scenarios",
               "working_candidate_file": str(WORKING_BASELINE), "comparison_candidate_fingerprint": fingerprint(comparison_candidate),
               "comparison_full_fitness": float(np.mean([r["fitness"] for r in other_scores])),
               "comparison_full_collections": sum(r["collected"] for r in other_scores),
               "failure_stop_reasons": {reason: sum(r["stop_reason"] == reason for r in failed) for reason in sorted({r["stop_reason"] for r in failed})},
               "verification": {"working_routes": route_checks, "comparison_routes": other_checks,
                                "all_30_working_routes_motion_and_turn_limits_match": True,
                                "no_new_journeys_or_parameter_changes": True},
               "note": "Offline inspection of saved paths only. Geometric suggestions are direct aim-after-move proposals on fixed recorded states, not terrain-aware four-step teacher labels, not executed and not guaranteed optimal. The comparison NN succeeds in this case but performs worse overall; it is not promoted. Known-case descriptive evidence does not identify a specific internal layer as the cause.",
               "seconds": perf_counter()-start}
    save_json(output / "summary.json", summary)
    print("Results:", output, flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
