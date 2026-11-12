"""Compare ordinary versus 3x approach weighting from the same 0.95 rover.

Both fit 41 steering-output parameters to the SAME current-rover observations.
Targets use direct aim after the predicted current movement within 44 units,
and existing four-step advice farther away. Each scenario retains equal total
loss weight. Saved NNs are evaluated on all 30 complete journeys.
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
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_four_step_steering as original
from _paths import ROOT, WORKING_BASELINE, PREDICTIVE_RESULTS
from compare_all_mask_blends import fingerprint, read_scores, run_checkpointed
from terrain_lookahead_teacher import choose_turn
from train_predictive_all_scenarios import scenario_score
from test_merged_sigmoid_scales import verify_routes
from inspect_working_failures import wrap
from morphing_udp import udp, Rover, Record, SCENARIO_POSITIONS, MAX_DV, MAX_DA

CORRECTION = PREDICTIVE_RESULTS / "steering_correction_20261112_153741_728020Z"
INCUMBENTS = PREDICTIVE_RESULTS / "merged_sigmoid_scales_20261111_172834_700308Z"


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def collect_case(source, m, s, expected_route, expected_score, near_distance):
    """Observe labels while the unchanged NN drives; never replace its output."""
    rover, record = Rover(source.copy()), Record()
    target = SCENARIO_POSITIONS[m][s][2:4]
    lists = {key: [] for key in ("features", "targets", "commands", "distance", "near", "states", "input_memories", "positions", "headings")}
    def observe(controller, inputs, output):
        mode_command, turn, memory = output
        position = rover.position.detach().clone()
        heading, mode, cooldown = float(rover.angle), int(rover.current_mode), int(rover.cooldown)
        distance = float((target-position).norm())
        near = distance <= near_distance
        if near:
            _, patch = udp.env.extract_local_view(position, heading, m)
            speed = rover.velocity_calculation(patch)
            reached = position + MAX_DV*speed*rover.direction
            remaining = (target-reached).detach().cpu().numpy()
            bearing = float(np.arctan2(float(remaining[1]), float(remaining[0])))
            advice = float(np.clip(wrap(bearing-heading)/MAX_DA, -1., 1.))
        else:
            advice = choose_turn(rover, inputs[0], target.numpy(), m, bool(mode_command.item() > 0), 4)
        assert torch.equal(rover.position, position)
        assert (float(rover.angle), int(rover.current_mode), int(rover.cooldown)) == (heading, mode, cooldown)
        lists["features"].append(memory.detach().reshape(40).numpy().copy())
        lists["targets"].append(advice)
        lists["commands"].append(float(turn.item()))
        lists["distance"].append(distance)
        lists["near"].append(near)
        lists["states"].append(inputs[1].detach().reshape(9).numpy().copy())
        lists["input_memories"].append(inputs[2].detach().reshape(40).numpy().copy())
        lists["positions"].append(position.numpy().copy())
        lists["headings"].append(heading)
        return None
    handle = rover.Control.register_forward_hook(observe)
    try:
        with torch.no_grad():
            result = udp.run_single_scenario(rover, m, s, record)
    finally:
        handle.remove()
    for field in ("x", "y", "direction", "mode", "mode_efficiency"):
        assert np.array_equal(record[m][s][field], expected_route[field]), field
    assert abs(scenario_score(result)-expected_score["fitness"]) < 1e-6
    assert (float(result[0]) == 0) == expected_score["collected"]
    assert np.array_equal(np.asarray(rover.chromosome), source)
    return {key: np.asarray(value, dtype=bool if key == "near" else np.float32) for key, value in lists.items()}


def collect(source, output, settings, baseline_rows, baseline_routes):
    all_arrays, groups, counts = [], [], []
    controller = Rover(source.copy()).Control
    for row in baseline_rows:
        m, s = row["map"]-1, row["scenario"]-1
        folder = output / "cases" / f"map_{m+1}_scenario_{s+1}"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "examples.npz"
        expected_count = len(baseline_routes[m][s]["x"])-1
        identity = {"source": settings, "map": m+1, "scenario": s+1, "examples": expected_count,
                    "fitness": row["fitness"], "collected": row["collected"]}
        if (folder / "case.json").exists():
            saved = json.loads((folder / "case.json").read_text())
            assert saved["identity"] == identity
            assert hashlib.sha256(path.read_bytes()).hexdigest() == saved["examples_sha256"]
            with np.load(path, allow_pickle=False) as data:
                arrays = {k: data[k].copy() for k in data.files}
            status = "reused"
        else:
            print(f"Collecting current NN examples: Map {m+1}, Scenario {s+1}...", flush=True)
            arrays = collect_case(source, m, s, baseline_routes[m][s], row, settings["near_distance"])
            np.savez_compressed(path, **arrays)
            save_json(folder / "case.json", {"identity": identity, "examples_sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
            status = "new"
        assert arrays["features"].shape == arrays["input_memories"].shape == (expected_count, 40)
        assert arrays["states"].shape == (expected_count, 9)
        assert all(np.isfinite(a).all() for a in arrays.values())
        assert np.max(abs(arrays["targets"])) <= 1
        assert np.array_equal(arrays["near"], arrays["distance"] <= settings["near_distance"])
        with torch.no_grad():
            commands = controller.output(torch.from_numpy(arrays["features"]))[:, 1].clamp(-1, 1).numpy()
        assert np.allclose(commands, arrays["commands"], rtol=0, atol=2e-6)
        all_arrays.append(arrays)
        groups.append(np.full(expected_count, m*5+s, dtype=np.int64))
        counts.append({"map": m+1, "scenario": s+1, "examples": expected_count, "near_examples": int(arrays["near"].sum())})
        print(f"  {len(counts)}/30 cases | {expected_count} examples | {counts[-1]['near_examples']} near | {status}", flush=True)
    data = {k: np.concatenate([a[k] for a in all_arrays]) for k in all_arrays[0]}
    data["case_ids"] = np.concatenate(groups)
    np.savez_compressed(output / "training_examples.npz", **data)
    original.write_csv(output / "collection.csv", counts)
    return data


def loss_weights(case_ids, near, factor):
    """Equal total weight per case; near/far examples within it have ratio factor."""
    importance = np.where(near, factor, 1.).astype(np.float64)
    totals = np.bincount(case_ids, weights=importance, minlength=30)
    weights = importance/(30*totals[case_ids])
    assert np.allclose(np.bincount(case_ids, weights=weights, minlength=30), 1/30)
    return torch.tensor(weights, dtype=torch.float32)


def measurements(weight, bias, features, targets, common_weights, near, probe):
    with torch.no_grad():
        raw = F.linear(features, weight.reshape(1, 40), bias.reshape(1)).flatten()
        commands = raw.clamp(-1, 1)
        error = commands-targets
        near_weights = common_weights[near]/common_weights[near].sum()
        return {"common_raw_mse": float(((raw-targets).square()*common_weights).sum()),
                "common_command_mse": float((error.square()*common_weights).sum()),
                "common_turn_mae_degrees": float((error.abs()*common_weights).sum())*45,
                "near_turn_mae_degrees": float((error[near].abs()*near_weights).sum())*45,
                "critical_command": float(commands[probe]), "critical_turn_degrees": float(commands[probe])*45,
                "critical_turn_error_degrees": float(abs(commands[probe]-targets[probe]))*45}


def train(source, data, factor, output, settings, probe):
    controller = Rover(source.copy()).Control
    weight = torch.nn.Parameter(controller.output.weight[1].detach().clone())
    bias = torch.nn.Parameter(controller.output.bias[1].detach().clone())
    optimizer = torch.optim.Adam([weight, bias], lr=settings["learning_rate"])
    features, targets = torch.from_numpy(data["features"]), torch.from_numpy(data["targets"])
    near = torch.from_numpy(data["near"])
    common = loss_weights(data["case_ids"], data["near"], 1.)
    weights = loss_weights(data["case_ids"], data["near"], factor)
    np.save(output / "loss_weights.npy", weights.numpy())
    history = [{"update": 0, **measurements(weight, bias, features, targets, common, near, probe)}]
    for epoch in range(1, settings["updates"]+1):
        raw = F.linear(features, weight.reshape(1, 40), bias.reshape(1)).flatten()
        loss = ((raw-targets).square()*weights).sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            weight.clamp_(-100, 100)
            bias.clamp_(-100, 100)
        if epoch % 20 == 0 or epoch == settings["updates"]:
            metrics = measurements(weight, bias, features, targets, common, near, probe)
            history.append({"update": epoch, **metrics})
            print(f"  {output.name} | update {epoch} | near MAE {metrics['near_turn_mae_degrees']:.3f} degrees | approach turn {metrics['critical_turn_degrees']:.3f}", flush=True)
    candidate = original.export(source, weight, bias)
    path = output / "candidate.npy"
    if path.exists():
        assert np.array_equal(candidate, np.load(path, allow_pickle=False)), "Training replay differs"
    else:
        np.save(path, candidate)
    fit = measurements(weight, bias, features, targets, common, near, probe)
    with torch.no_grad():
        fit["training_objective_raw_mse"] = float(((F.linear(features, weight.reshape(1, 40), bias.reshape(1)).flatten()-targets).square()*weights).sum())
    fit["near_total_loss_weight"] = float(weights[near].sum())
    save_json(output / "fit.json", fit)
    original.write_csv(output / "training_history.csv", history)
    return np.load(path, allow_pickle=False), fit, history[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--updates", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=.0001)
    parser.add_argument("--near-factor", type=float, default=3.)
    parser.add_argument("--near-distance", type=float, default=4*MAX_DV)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--collect-only", action="store_true")
    args = parser.parse_args()
    if args.output and args.resume:
        parser.error("Use --output or --resume")
    if args.updates < 1 or not all(np.isfinite(v) and v > 0 for v in (args.learning_rate, args.near_factor, args.near_distance)) or args.near_factor <= 1:
        parser.error("Use positive settings and near factor > 1")
    start = perf_counter()
    torch.set_num_threads(1)
    torch.manual_seed(44)
    source = np.load(WORKING_BASELINE, allow_pickle=False)
    metadata = json.loads(WORKING_BASELINE.with_suffix(".json").read_text())
    identity = original.identity(source)
    assert identity["candidate_fingerprint"] == metadata["candidate_fingerprint"]
    assert hashlib.sha256(WORKING_BASELINE.read_bytes()).hexdigest() == metadata["file_sha256"]
    assert all(metadata["settings"][k] == v for k, v in identity.items() if k != "candidate_fingerprint")
    correction = json.loads((CORRECTION / "summary.json").read_text())
    assert correction["source_identity"] == identity
    settings = {**identity, "updates": args.updates, "learning_rate": args.learning_rate,
                "near_factor": args.near_factor, "near_distance": args.near_distance,
                "target_rule": "direct aim after current movement when distance before movement <= threshold; four-step teacher otherwise",
                "loss": "raw steering MSE; equal total scenario weights; near/far ratio within case differs only",
                "trainable_parameters": 41, "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "critical_reference_sha256": hashlib.sha256((CORRECTION / "summary.json").read_bytes()).hexdigest()}
    output = args.resume or args.output or PREDICTIVE_RESULTS / ("approach_weighting_"+datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%fZ"))
    if args.resume:
        assert json.loads((output / "settings.json").read_text()) == settings
    else:
        output.mkdir(parents=True, exist_ok=False)
        save_json(output / "settings.json", settings)
        np.save(output / "starting_candidate.npy", source)
    print("Results:", output, flush=True)
    baseline_rows = read_scores(ROOT / metadata["scores"])
    baseline_routes = json.loads((ROOT / metadata["routes"]).read_text())
    verify_routes(baseline_rows, ROOT / metadata["routes"])
    data = collect(source, output, settings, baseline_rows, baseline_routes)
    # Locate movement 395 in the unchanged working-rover examples and match it
    # to the successful intervention's saved tensors and command.
    indices = np.flatnonzero(data["case_ids"] == 27)
    probe = int(indices[394])
    with np.load(CORRECTION / "state_at_correction.npz", allow_pickle=False) as saved:
        assert np.array_equal(data["features"][probe], saved["output_memory"].reshape(40))
        assert np.array_equal(data["input_memories"][probe], saved["input_memory"].reshape(40))
        assert np.array_equal(data["states"][probe], saved["state"].reshape(9))
        assert np.array_equal(data["positions"][probe], saved["position"])
    assert data["near"][probe]
    assert data["targets"][probe] == np.float32(correction["intervention"]["applied_command"])
    collection = {"examples": len(data["targets"]), "near_examples": int(data["near"].sum()),
                  "cases_with_near_examples": len(np.unique(data["case_ids"][data["near"]])),
                  "dataset_sha256": hashlib.sha256((output / "training_examples.npz").read_bytes()).hexdigest(),
                  "critical_example_index": probe, "critical_target_degrees": float(data["targets"][probe])*45,
                  "all_source_routes_reproduced_exactly": True, "critical_example_matches_verified_correction": True}
    save_json(output / "collection_summary.json", collection)
    print("Collection:", json.dumps(collection), flush=True)
    if args.collect_only:
        return
    fits, trained = {}, {}
    for name, factor in (("ordinary", 1.), ("near_x3", args.near_factor)):
        folder = output / name
        folder.mkdir(exist_ok=True)
        trained[name], fits[name], before = train(source, data, factor, folder, settings, probe)
    incumbent_settings = json.loads((INCUMBENTS / "settings.json").read_text())
    assert all(incumbent_settings[k] == v for k, v in identity.items() if k != "candidate_fingerprint")
    reference = PREDICTIVE_RESULTS / "four_step_steering_20261106_144038_138607Z"
    comparisons = {
        "working_0.95": (source, baseline_rows),
        "original_fitness_winner": (np.load(reference / "starting_candidate.npy", allow_pickle=False), read_scores(original.SOURCE / "network/mask_2/network.csv")),
        "existing_collection_winner": (np.load(INCUMBENTS / "best_collection_candidate.npy", allow_pickle=False), read_scores(INCUMBENTS / "scale_0.9/network.csv")),
    }
    checks = {}
    cases = [(m, s) for m in range(6) for s in range(5)]
    def run_nn(rover, m, s, record, unused):
        with torch.no_grad():
            return udp.run_single_scenario(rover, m, s, record)
    for name, candidate in trained.items():
        folder = output / name
        print(f"Evaluating saved {name} NN on all 30 actual journeys...", flush=True)
        rows = run_checkpointed(candidate, folder, cases, scenario_runner=run_nn, result_prefix="network")
        checks[name] = verify_routes(rows, folder / "network_routes.json")
        comparisons[name] = (candidate, rows)
    results, per_case = [], []
    for name, (candidate, rows) in comparisons.items():
        assert [(r["map"]-1, r["scenario"]-1) for r in rows] == cases
        results.append({"method": name, "fitness": float(np.mean([r["fitness"] for r in rows])),
                        "collected": sum(r["collected"] for r in rows), "candidate_fingerprint": fingerprint(candidate),
                        "scores_reused": name not in trained, "map6_scenario3_collected": rows[27]["collected"],
                        "map6_scenario3_fitness": rows[27]["fitness"]})
        per_case.extend({"method": name, **r, "difference_from_working": r["fitness"]-a["fitness"]}
                        for a, r in zip(baseline_rows, rows))
    winner = min(results, key=lambda r: r["fitness"])
    collection_winner = max(results, key=lambda r: (r["collected"], -r["fitness"]))
    np.save(output / "best_candidate.npy", comparisons[winner["method"]][0])
    np.save(output / "best_collection_candidate.npy", comparisons[collection_winner["method"]][0])
    original.write_csv(output / "comparison.csv", results)
    original.write_csv(output / "scenario_comparison.csv", per_case)
    summary = {"complete": True, "source_identity": identity, "collection": collection,
               "before_training": before, "fits": fits, "results": results,
               "fitness_winner": winner["method"], "collection_winner": collection_winner["method"],
               "verification": checks, "minutes_this_invocation": (perf_counter()-start)/60,
               "note": "Same current-rover examples, starting weights, 41 parameters, Adam settings and update count. Only relative approach-example weights differ. Clipped-command metrics use common weights; training fits raw steering. All training and evaluation use the known 30 scenarios; fixed-observation fit need not predict actual journeys."}
    save_json(output / "summary.json", summary)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), layout="constrained")
    fit_rows = [before, fits["ordinary"], fits["near_x3"]]
    labels = ["Working", "Ordinary", "Near x3"]
    axes[0].bar(labels, [r["critical_turn_degrees"] for r in fit_rows])
    axes[0].axhline(collection["critical_target_degrees"], color="red", linestyle="--", label="Verified correction target")
    axes[0].set(title="Fixed approach: Map 6 Scenario 3, movement 395", ylabel="Steering turn (degrees)");axes[0].legend(fontsize=8)
    axes[1].bar(labels, [r["near_turn_mae_degrees"] for r in fit_rows])
    axes[1].set(title="Copying error on source-rover near examples", ylabel="Common-weight turn MAE (degrees)")
    bars=axes[2].bar(["Working", "Best fitness", "21-sample NN", "Ordinary", "Near x3"], [r["fitness"] for r in results])
    for bar, row in zip(bars, results):
        axes[2].text(bar.get_x()+bar.get_width()/2, bar.get_height(), f"{row['fitness']:.3f}\n{row['collected']}/30", ha="center", va="bottom")
    axes[2].set(title="Saved NN journeys: lower fitness is better", ylabel="Mean fitness", ylim=(0, max(r["fitness"] for r in results)*1.25));axes[2].tick_params(axis="x", labelrotation=25)
    fig.savefig(output / "approach_weighting.png", dpi=140);plt.close(fig)
    print(json.dumps({k: summary[k] for k in ("fits", "results", "fitness_winner", "collection_winner", "minutes_this_invocation")}, indent=2), flush=True)
    if sys.platform == "win32":
        import winsound
        winsound.MessageBeep()


if __name__ == "__main__":
    main()
