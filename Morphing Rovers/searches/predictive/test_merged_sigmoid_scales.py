"""Test chromosome-compatible scales before the terrain/state Sigmoid.

Scale lin2.weight, lin3.weight and lin3.bias together. Check saved exports,
measure the existing ten traced observations, then evaluate 30 fresh journeys
per scale. No fitting, teacher overrides, mask or activation-code changes.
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_four_step_steering as original
from compare_all_mask_blends import fingerprint, read_scores, run_checkpointed
from trace_feature_pairs import record_forward, saturation, rms
from morphing_udp import Rover, udp, SCENARIO_POSITIONS, SAMPLE_RADIUS, MAX_VELOCITY, MAX_TIME, MIN_BORDER_DISTANCE

REFERENCE = original.PREDICTIVE_RESULTS / "four_step_steering_20261106_144038_138607Z"
TRACE = original.PREDICTIVE_RESULTS / "feature_pair_trace_20261111_171928_491470Z"
SCALES = (.9, .5)
SCOPE = {"lin2.weight", "lin3.weight", "lin3.bias"}


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def find_saved_scale(run, name):
    """Follow prior reuse links without copying or rerunning old journeys."""
    seen = set()
    while run is not None:
        run = Path(run).resolve()
        if run in seen:
            raise ValueError("Cycle in previous scale-run references")
        seen.add(run)
        folder = run / name
        if (folder / "candidate.npy").is_file():
            return folder
        run = json.loads((run / "summary.json").read_text()).get("reused_run")
    raise FileNotFoundError(f"No saved candidate and journey folder for {name}")


def scaled_candidate(source, scale):
    rover = Rover(source.copy())
    before = {name: value.detach().clone() for name, value in rover.Control.named_parameters()}
    assert rover.Control.lin2.bias is None
    with torch.no_grad():
        for name, value in rover.Control.named_parameters():
            if name in SCOPE:
                value.mul_(scale)
    candidate = np.asarray(rover.chromosome).copy()
    assert np.array_equal(candidate[:484], source[:484])
    assert np.array_equal(candidate[-7:], source[-7:])
    lower, upper = (np.asarray(bound) for bound in udp.get_bounds())
    assert np.isfinite(candidate).all() and np.all(candidate >= lower) and np.all(candidate <= upper)
    reloaded = Rover(candidate.copy())
    assert np.array_equal(candidate, np.asarray(reloaded.chromosome))
    changed = {}
    for name, value in reloaded.Control.named_parameters():
        expected = before[name] * scale if name in SCOPE else before[name]
        assert torch.equal(value, expected), name
        changed[name] = int(torch.count_nonzero(value != before[name]).item())
    assert all(count == 0 for name, count in changed.items() if name not in SCOPE)
    return candidate, {name: count for name, count in changed.items() if count}


def inspect_snapshots(candidate, scale):
    """Fixed ten selected observations, not a representative dataset estimate."""
    controller = Rover(candidate.copy()).Control
    stats, pair_distances, errors = [], [], []
    for pair in range(1, 6):
        traces = []
        with np.load(TRACE / f"pair_{pair}_stages.npz", allow_pickle=False) as saved:
            for side in ("a", "b"):
                inputs = [torch.from_numpy(saved[f"{side}_{key}"].copy()) for key in
                          ("terrain_input", "state_input", "memory_input")]
                with torch.no_grad():
                    trace = record_forward(controller, *inputs)
                    mode, turn, memory = controller(*inputs)
                assert np.array_equal(memory.numpy(), trace["final_features"])
                assert np.array_equal(turn.numpy(), trace["steering"])
                assert np.array_equal(mode.numpy(), trace["raw_output"][:, 0])
                error = float(np.max(abs(trace["combined_sum"] - scale * saved[f"{side}_combined_sum"])))
                errors.append(error)
                assert np.allclose(trace["combined_sum"], scale * saved[f"{side}_combined_sum"], atol=1e-5, rtol=2e-5)
                if scale == 1:
                    assert np.array_equal(trace["final_features"], saved[f"{side}_final_features"])
                stats.append(saturation("merged_sigmoid", trace)["low_slope_fraction"])
                traces.append(trace)
        pair_distances.append({"pair": pair, "merged_output_difference_rms": rms(traces[0]["combined_act4"]-traces[1]["combined_act4"]),
                               "final_feature_difference_rms": rms(traces[0]["final_features"]-traces[1]["final_features"])})
    return {"scale": scale, "selected_observations": 10, "low_slope_fraction": float(np.mean(stats)),
            "maximum_logit_scaling_error": max(errors), "pair_distances": pair_distances}


def verify_routes(rows, path):
    routes = json.loads(path.read_text())
    maximum_error = 0.
    for row in rows:
        m, s = row["map"]-1, row["scenario"]-1
        route = routes[m][s]
        positions = np.column_stack([route["x"], route["y"]])
        target = np.asarray(SCENARIO_POSITIONS[m][s][2:4], dtype=float)
        original_distance = np.linalg.norm(target-positions[0])
        final_distance = np.linalg.norm(target-positions[-1])
        height, width = udp.env.heightmap_sizes[m]
        x, y = positions[-1]
        in_bounds = (MIN_BORDER_DISTANCE <= x <= width-MIN_BORDER_DISTANCE and
                     MIN_BORDER_DISTANCE <= y <= height-MIN_BORDER_DISTANCE)
        collected = bool(in_bounds and final_distance <= SAMPLE_RADIUS)
        assert collected == row["collected"]
        # The official simulator returns zero-based timestep, not movement count.
        fitness = ((len(positions)-2)*MAX_VELOCITY/original_distance if collected else
                   (1+final_distance/original_distance)*MAX_TIME*MAX_VELOCITY/original_distance)
        error = abs(float(fitness)-row["fitness"])
        maximum_error = max(maximum_error, error)
        assert error < 2e-5, (m, s, error)
    return {"cases": len(rows), "maximum_route_fitness_error": maximum_error, "collection_flags_match": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--scales", type=float, nargs="+", default=list(SCALES),
                        help="Independent scales applied to the fixed source candidate")
    parser.add_argument("--reuse", type=Path,
                        help="Completed scale run to include without repeating its journeys")
    args = parser.parse_args()
    if args.output and args.resume:
        parser.error("Use --output or --resume")
    if not all(np.isfinite(s) and s > 0 for s in args.scales) or len(set(args.scales)) != len(args.scales):
        parser.error("Scales must be distinct positive finite numbers")
    started = perf_counter()
    torch.set_num_threads(1)
    source = np.load(REFERENCE / "starting_candidate.npy", allow_pickle=False)
    environment = original.identity(source)
    settings_before = json.loads((REFERENCE / "settings.json").read_text())
    assert all(settings_before[key] == environment[key] for key in environment)
    assert json.loads((TRACE / "summary.json").read_text())["source_identity"] == environment
    unit, unchanged = scaled_candidate(source, 1.)
    assert np.array_equal(unit, source) and unchanged == {}
    cached = None
    if args.reuse:
        previous_settings = json.loads((args.reuse / "settings.json").read_text())
        assert all(previous_settings[key] == environment[key] for key in environment), "Reuse source/environment differs"
        assert previous_settings["parameter_scope"] == sorted(SCOPE)
        cached = json.loads((args.reuse / "summary.json").read_text())
        assert cached["complete"]
    settings = {**environment, "scales": args.scales, "parameter_scope": sorted(SCOPE),
                "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "reused_run": str(args.reuse.resolve()) if args.reuse else None,
                "reused_summary_sha256": hashlib.sha256((args.reuse / "summary.json").read_bytes()).hexdigest() if args.reuse else None,
                "training": False, "teacher_override": False}
    output = args.resume or args.output or original.PREDICTIVE_RESULTS / (
        "merged_sigmoid_scales_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%fZ"))
    if args.resume:
        assert json.loads((output / "settings.json").read_text()) == settings
    else:
        output.mkdir(parents=True, exist_ok=False)
        save_json(output / "settings.json", settings)
    print("Results:", output, flush=True)
    baseline = read_scores(original.SOURCE / "network/mask_2/network.csv")
    alternative = np.load(REFERENCE / "epoch_100/candidate.npy", allow_pickle=False)
    comparisons = {"baseline": (source, baseline),
                   "existing_19_collection": (alternative, read_scores(REFERENCE / "epoch_100/network.csv"))}
    snapshots = [inspect_snapshots(unit, 1.)]
    verification = {}
    new_methods = set()
    if cached:
        # Reconstruct each cached export from the same source, then check its
        # saved fingerprint, complete scores and routes before admitting it.
        for previous in cached["results"]:
            name = previous["method"]
            if name in comparisons:
                assert previous["candidate_fingerprint"] == fingerprint(comparisons[name][0])
                continue
            if not name.startswith("scale_"):
                continue
            scale = float(name.removeprefix("scale_"))
            trial, changed = scaled_candidate(source, scale)
            folder = find_saved_scale(args.reuse, name)
            assert np.array_equal(trial, np.load(folder / "candidate.npy", allow_pickle=False))
            assert fingerprint(trial) == previous["candidate_fingerprint"]
            rows = read_scores(folder / "network.csv")
            assert len(rows) == 30
            assert abs(np.mean([r["fitness"] for r in rows])-previous["fitness"]) < 1e-12
            assert sum(r["collected"] for r in rows) == previous["collected"]
            verification[name] = {"scores_reused": True, "changed_parameters": changed,
                                  **verify_routes(rows, folder / "network_routes.json")}
            comparisons[name] = (trial, rows)
            snapshots.append(inspect_snapshots(trial, scale))
            print(f"Reusing {name}: all 30 saved journeys verified.", flush=True)
    cases = [(m, s) for m in range(6) for s in range(5)]
    def run_nn(rover, m, s, record, unused):
        with torch.no_grad():
            return udp.run_single_scenario(rover, m, s, record)
    for scale in args.scales:
        name = f"scale_{scale:g}"
        if name in comparisons:
            print(f"{name} already verified; no repeated journeys.", flush=True)
            continue
        folder = output / name
        folder.mkdir(exist_ok=True)
        trial, changed = scaled_candidate(source, scale)
        saved = folder / "candidate.npy"
        if saved.exists():
            assert np.array_equal(np.load(saved, allow_pickle=False), trial)
        else:
            np.save(saved, trial)
        trial = np.load(saved, allow_pickle=False)
        snapshots.append(inspect_snapshots(trial, scale))
        save_json(output / "snapshot_checks.json", snapshots)
        print(f"Scale {scale:g}: export/forward checks passed; evaluating 30 NN journeys...", flush=True)
        rows = run_checkpointed(trial, folder, cases, scenario_runner=run_nn, result_prefix="network")
        new_methods.add(name)
        verification[name] = {"changed_parameters": changed, **verify_routes(rows, folder / "network_routes.json")}
        comparisons[name] = (trial, rows)
    results, per_case = [], []
    for name, (candidate, rows) in comparisons.items():
        assert [(r["map"]-1, r["scenario"]-1) for r in rows] == cases
        results.append({"method": name, "fitness": float(np.mean([r["fitness"] for r in rows])),
                        "collected": sum(r["collected"] for r in rows), "candidate_fingerprint": fingerprint(candidate),
                        "scores_reused": name not in new_methods})
        per_case.extend({"method": name, **r, "fitness_change_from_baseline": r["fitness"]-base["fitness"]}
                        for base, r in zip(baseline, rows))
    winner = min(results, key=lambda r: r["fitness"])
    collection_winner = max(results, key=lambda r: (r["collected"], -r["fitness"]))
    np.save(output / "best_candidate.npy", comparisons[winner["method"]][0])
    np.save(output / "best_collection_candidate.npy", comparisons[collection_winner["method"]][0])
    original.write_csv(output / "comparison.csv", results)
    original.write_csv(output / "scenario_comparison.csv", per_case)
    summary = {"complete": True, "results": results, "fitness_winner": winner["method"],
               "collection_winner": collection_winner["method"], "snapshot_checks": snapshots,
               "verification": verification, "new_scales": args.scales,
               "reused_run": settings["reused_run"], "minutes_this_invocation": (perf_counter()-started)/60,
               "note": "Direct pre-Sigmoid scaling without fitting. Existing chromosome format; masks and activation codes fixed. "
                       "Ten deliberately selected observations contextualize saturation, not a population estimate. "
                       "Actual NN journeys carry their own memory; morph outputs may change despite fixed output weights. "
                       "Same known 30 scenarios, not unseen-map validation. Failure would not rule out retraining after rescaling."}
    save_json(output / "summary.json", summary)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(max(13, 1.9*len(results)), 4.5), layout="constrained")
    snapshots.sort(key=lambda r: r["scale"], reverse=True)
    axes[0].bar([f"{r['scale']:g}" for r in snapshots], [r["low_slope_fraction"]*100 for r in snapshots])
    axes[0].set(title="Merged Sigmoid: ten selected observations", xlabel="Input scale", ylabel="Low-slope units (%)", ylim=(0, 100))
    labels = [r["method"].replace("existing_19_collection", "19-sample NN").replace("scale_", "Scale ") for r in results]
    bars = axes[1].bar(labels, [r["fitness"] for r in results])
    for bar, r in zip(bars, results):
        axes[1].text(bar.get_x()+bar.get_width()/2, bar.get_height(), f"{r['fitness']:.3f}\n{r['collected']}/30", ha="center", va="bottom")
    axes[1].set(title="Actual NN journeys: lower fitness is better", ylabel="Mean fitness", ylim=(0, max(r["fitness"] for r in results)*1.25))
    axes[1].tick_params(axis="x", labelrotation=25)
    fig.savefig(output / "merged_sigmoid_scales.png", dpi=140)
    plt.close(fig)
    print(json.dumps(summary, indent=2), flush=True)
    if sys.platform == "win32":
        import winsound
        winsound.MessageBeep()


if __name__ == "__main__":
    main()
