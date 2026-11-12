"""Replay one failed approach and replace one turn with direct geometric aim.

Default: Map 6 Scenario 3, movement 395, selected in experiment 44. First replay
the original case to recover its recurrent memory. Verify the intervention's
prefix and correction-point inputs, change one steering command, then allow the
unchanged NN to drive again. This is an external diagnostic intervention.
"""

import argparse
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
from compare_all_mask_blends import read_scores
from inspect_working_failures import analyze, wrap
from test_merged_sigmoid_scales import verify_routes
from train_predictive_all_scenarios import scenario_score
from morphing_udp import udp, Rover, Record, SCENARIO_POSITIONS, SAMPLE_RADIUS, MAX_DV, MAX_DA

DIAGNOSTIC = PREDICTIVE_RESULTS / "working_failure_20261111_185507_550301Z"


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, default=lambda scalar: scalar.item()), encoding="utf-8")


def snapshot(rover, inputs, output):
    return {"position": rover.position.detach().cpu().numpy().copy(),
            "heading": float(rover.angle), "mode": int(rover.current_mode),
            "cooldown": int(rover.cooldown), "previous_speed_factor": float(rover.mode_efficiency),
            "inputs": [x.detach().clone() for x in inputs],
            "outputs": [x.detach().clone() for x in output]}


def run_case(candidate, m, s, correction_step, reference=None):
    rover, recording = Rover(candidate.copy()), Record()
    target = SCENARIO_POSITIONS[m][s][2:4]
    rows, saved, intervention = [], None, None

    def hook(controller, inputs, output):
        nonlocal saved, intervention
        step = len(rows)+1
        mode, nn_turn, memory = output
        command = float(nn_turn.item())
        applied = command
        if step == correction_step:
            saved = snapshot(rover, inputs, output)
            if reference is not None:
                # These are the state and memory actually reached by the NN;
                # neither is replaced with a more convenient reference value.
                for key in ("heading", "mode", "cooldown", "previous_speed_factor"):
                    assert saved[key] == reference[key], key
                assert np.array_equal(saved["position"], reference["position"])
                assert all(torch.equal(a, b) for a, b in zip(saved["inputs"], reference["inputs"]))
                assert all(torch.equal(a, b) for a, b in zip(saved["outputs"], reference["outputs"]))
                _, patch = udp.env.extract_local_view(rover.position, float(rover.angle), m)
                speed = rover.velocity_calculation(patch)
                # Match simulator order: predict this movement with OLD heading
                # and PRE-morph speed, then aim from that reached position.
                predicted_position = rover.position + MAX_DV * speed * rover.direction
                remaining = (target-predicted_position).detach().cpu().numpy()
                bearing = float(np.arctan2(float(remaining[1]), float(remaining[0])))
                desired = float(np.clip(wrap(bearing-float(rover.angle))/MAX_DA, -1., 1.))
                replacement = torch.full_like(nn_turn, desired)
                applied = float(replacement.item())
                intervention = {"movement_step": step, "original_NN_command": command,
                                "applied_command": applied, "original_turn_degrees": command*45,
                                "applied_turn_degrees": applied*45,
                                "predicted_position": predicted_position.detach().cpu().numpy().tolist(),
                                "predicted_distance_after_current_movement": float(np.linalg.norm(remaining)),
                                "pre_morph_speed_factor": float(speed),
                                "physical_state_inputs_memory_and_outputs_exactly_match_control": True}
        rows.append({"step": step, "NN_command": command, "applied_command": applied,
                     "NN_turn_degrees": command*45, "applied_turn_degrees": applied*45,
                     "overridden": step == correction_step and reference is not None,
                     "mode_request": float(mode.item())})
        if step == correction_step and reference is not None:
            return mode, replacement, memory
        return None

    handle = rover.Control.register_forward_hook(hook)
    try:
        with torch.no_grad():
            result = udp.run_single_scenario(rover, m, s, recording)
    finally:
        handle.remove()
    assert saved is not None
    assert np.array_equal(np.asarray(rover.chromosome), candidate)
    score = {"fitness": scenario_score(result), "collected": float(result[0]) == 0}
    metrics, geometry = analyze(recording[m][s], m, s, score)
    if reference is None:
        assert intervention is None and not any(row["overridden"] for row in rows)
    else:
        assert sum(row["overridden"] for row in rows) == 1
        assert all(row["applied_command"] == row["NN_command"] for row in rows if not row["overridden"])
    return recording, metrics, rows, geometry, saved, intervention


def plot(output, m, s, records, metrics, step):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    target = SCENARIO_POSITIONS[m][s][2:4].numpy()
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), layout="constrained")
    styles = [("control", "Original NN", "tab:orange"),
              ("correction", "One corrected turn, then NN", "tab:green")]
    for ax in axes[0]:
        ax.imshow(udp.env.heightmaps[m].flip(0), origin="lower", cmap="terrain")
        for name, label, color in styles:
            route = records[name][m][s]
            ax.plot(route["x"], route["y"], label=label, color=color, linewidth=1.6)
            ax.scatter(route["x"][-1], route["y"][-1], color=color, s=30, zorder=5)
        ax.scatter(*target, marker="+", color="red", s=60, label="Sample", zorder=6)
        ax.add_patch(Circle(target, SAMPLE_RADIUS, fill=False, color="red", linewidth=1.5))
        ax.set_aspect("equal")
    axes[0, 0].set(title="Full paths with the same NN weights", xlabel="Map x", ylabel="Map y")
    axes[0, 0].legend(fontsize=8)
    axes[0, 1].set(title="Final approach: red circle has radius 6", xlim=(target[0]-80, target[0]+80), ylim=(target[1]-80, target[1]+80))
    point = records["control"][m][s]
    axes[0, 1].scatter(point["x"][step], point["y"][step], color="black", marker="x", s=50, label=f"Position after movement {step}", zorder=7)
    axes[0, 1].legend(fontsize=8)
    for name, label, color in styles:
        route = records[name][m][s]
        positions = np.column_stack([route["x"], route["y"]])
        distance = np.linalg.norm(positions-target, axis=1)
        axes[1, 0].plot(range(len(distance)), distance, label=label, color=color)
        turns = np.diff(np.asarray(route["direction"], dtype=float))
        axes[1, 1].plot(range(1, len(route["direction"])), turns, label=label, color=color, marker=".")
    axes[1, 0].axhline(SAMPLE_RADIUS, color="red", linestyle="--", label="Collection radius")
    axes[1, 0].set(title="Distance after movement", xlabel="Completed movement steps", ylabel="Distance", xlim=(step-15, min(500, step+50)), ylim=(0, 160))
    axes[1, 0].legend(fontsize=8)
    axes[1, 1].set(title="Actual turns around the intervention", xlabel="Movement step", ylabel="Turn (degrees)", xlim=(step-8, step+10), ylim=(-48, 48))
    axes[1, 1].legend(fontsize=8)
    for ax in axes[1]:
        ax.axvline(step, color="black", linestyle=":")
        ax.grid(alpha=.2)
    corrected = metrics["correction"]
    fig.suptitle(f"Map {m+1}, Scenario {s+1}: change only steering at movement {step}\n"
                 f"Original: missed after {metrics['control']['movement_steps']} movements. "
                 f"Intervention: {'collected' if corrected['collected'] else 'missed'} after {corrected['movement_steps']}; "
                 f"final distance {corrected['final_distance']:.3f}. External correction; weights unchanged.")
    fig.savefig(output / "steering_correction.png", dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", type=int, default=395)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not 1 <= args.step <= 500:
        parser.error("Movement step must be between 1 and 500")
    start = perf_counter()
    torch.set_num_threads(1)
    candidate = np.load(WORKING_BASELINE, allow_pickle=False)
    metadata = json.loads(WORKING_BASELINE.with_suffix(".json").read_text())
    previous = json.loads((DIAGNOSTIC / "summary.json").read_text())
    identity = original.identity(candidate)
    assert identity == previous["source_identity"]
    assert hashlib.sha256(WORKING_BASELINE.read_bytes()).hexdigest() == metadata["file_sha256"]
    m, s = previous["selected_case"]["map"]-1, previous["selected_case"]["scenario"]-1
    cached_routes = json.loads((ROOT / metadata["routes"]).read_text())
    expected = next(row for row in read_scores(ROOT / metadata["scores"]) if (row["map"], row["scenario"]) == (m+1, s+1))
    output = args.output or PREDICTIVE_RESULTS / ("steering_correction_"+datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%fZ"))
    output.mkdir(parents=True, exist_ok=False)
    save_json(output / "settings.json", {**identity, "movement_step": args.step,
              "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "working_metadata_sha256": hashlib.sha256(WORKING_BASELINE.with_suffix(".json").read_bytes()).hexdigest()})
    print("Results:", output, flush=True)
    print("Replaying the unchanged case to recover and verify the correction-point memory...", flush=True)
    control, base_metrics, control_rows, base_geometry, state, _ = run_case(candidate, m, s, args.step)
    for field in ("x", "y", "mode", "direction", "mode_efficiency"):
        assert np.array_equal(control[m][s][field], cached_routes[m][s][field]), field
    assert abs(base_metrics["fitness"]-expected["fitness"]) < 1e-6
    assert base_metrics["collected"] == expected["collected"]
    print(f"Control matches the saved path. Applying one correction at movement {args.step}...", flush=True)
    corrected, new_metrics, corrected_rows, new_geometry, new_state, intervention = run_case(candidate, m, s, args.step, state)
    for field in ("x", "y", "mode", "mode_efficiency"):
        assert np.array_equal(control[m][s][field][:args.step+1], corrected[m][s][field][:args.step+1]), field
    assert np.array_equal(control[m][s]["direction"][:args.step], corrected[m][s]["direction"][:args.step])
    actual_position = [corrected[m][s]["x"][args.step], corrected[m][s]["y"][args.step]]
    assert np.array_equal(np.asarray(actual_position, dtype=np.float32), np.asarray(intervention["predicted_position"], dtype=np.float32))
    assert np.array_equal(candidate, np.load(WORKING_BASELINE, allow_pickle=False))
    records = {"control": control, "correction": corrected}
    metrics = {"control": base_metrics, "correction": new_metrics}
    for name, record in records.items():
        save_json(output / f"{name}_routes.json", record.data)
        check = [{"map": m+1, "scenario": s+1, "fitness": metrics[name]["fitness"], "collected": metrics[name]["collected"]}]
        metrics[name]["route_score_check"] = verify_routes(check, output / f"{name}_routes.json")
    original.write_csv(output / "control_commands.csv", control_rows)
    original.write_csv(output / "corrected_commands.csv", corrected_rows)
    original.write_csv(output / "control_geometry.csv", base_geometry)
    original.write_csv(output / "corrected_geometry.csv", new_geometry)
    np.savez_compressed(output / "state_at_correction.npz", position=state["position"],
                        terrain=state["inputs"][0].numpy(), state=state["inputs"][1].numpy(),
                        input_memory=state["inputs"][2].numpy(), output_memory=state["outputs"][2].numpy())
    save_json(output / "physical_state_at_correction.json", {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in state.items() if k not in ("inputs", "outputs")})
    plot(output, m, s, records, metrics, args.step)
    summary = {"complete": True, "source_identity": identity, "map": m+1, "scenario": s+1,
               "metrics": metrics, "intervention": intervention,
               "verification": {"unchanged_control_matches_every_cached_route_field_exactly": True,
                                "prefix_and_correction_state_inputs_memory_and_NN_outputs_match_exactly": True,
                                "predicted_current_movement_position_matches_exactly": True,
                                "exactly_one_turn_overridden_then_NN_resumes": True,
                                "candidate_and_parameters_unchanged": True},
               "note": "One known case, one externally replaced steering output. This is diagnostic recovery, not a trained/exported NN improvement or a new all-scenario fitness score. The changed command leaves mode request and recurrent output unchanged; future NN inputs evolve with the corrected trajectory.",
               "seconds": perf_counter()-start}
    save_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
