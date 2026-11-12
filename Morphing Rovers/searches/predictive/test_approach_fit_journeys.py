"""Evaluate the four experiment-47 steering fits on complete native NN journeys.

Reuse the saved coefficients; export/reload each candidate before evaluation.
No teacher overrides, new fitting, or changes to the working baseline.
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
from _paths import ROOT, WORKING_BASELINE, PREDICTIVE_RESULTS
from compare_all_mask_blends import fingerprint, read_scores, run_checkpointed
from compare_approach_weighting import measurements, CORRECTION, INCUMBENTS
from test_merged_sigmoid_scales import verify_routes
from morphing_udp import Rover, udp

FITS = PREDICTIVE_RESULTS / "approach_fit_diagnostic_20261112_163311_917498Z"
DATA = PREDICTIVE_RESULTS / "approach_weighting_20261112_155222_045021Z"
METHODS = ("ordinary_best", "ordinary_forced", "near_x3_best", "near_x3_forced")


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if args.output and args.resume:
        parser.error("Use --output or --resume")
    start = perf_counter()
    torch.set_num_threads(1)
    source = np.load(WORKING_BASELINE, allow_pickle=False)
    identity = original.identity(source)
    fit_summary = json.loads((FITS / "summary.json").read_text())
    data_summary = json.loads((DATA / "summary.json").read_text())
    assert fit_summary["complete"] and data_summary["complete"]
    assert identity == fit_summary["source_identity"] == data_summary["source_identity"]
    assert np.array_equal(source, np.load(DATA / "starting_candidate.npy", allow_pickle=False))
    dataset_hash = hashlib.sha256((DATA / "training_examples.npz").read_bytes()).hexdigest()
    assert dataset_hash == fit_summary["dataset_sha256"] == data_summary["collection"]["dataset_sha256"]
    metadata = json.loads(WORKING_BASELINE.with_suffix(".json").read_text())
    assert hashlib.sha256(WORKING_BASELINE.read_bytes()).hexdigest() == metadata["file_sha256"]
    settings = {"source_identity": identity, "fit_run": str(FITS), "dataset_sha256": dataset_hash,
                "coefficient_file_sha256": hashlib.sha256((FITS / "linear_fit_probes.npz").read_bytes()).hexdigest(),
                "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "methods": list(METHODS), "parameter_scope": "output.weight[1] and output.bias[1] only",
                "evaluation": "all 30 native NN journeys, no output overrides"}
    output = args.resume or args.output or PREDICTIVE_RESULTS / ("approach_fit_journeys_"+datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%fZ"))
    if args.resume:
        assert json.loads((output / "settings.json").read_text()) == settings
    else:
        output.mkdir(parents=True, exist_ok=False)
        save_json(output / "settings.json", settings)
        np.save(output / "starting_candidate.npy", source)
    print("Results:", output, flush=True)
    with np.load(DATA / "training_examples.npz", allow_pickle=False) as saved:
        features = torch.from_numpy(saved["features"].copy())
        targets = torch.from_numpy(saved["targets"].copy())
        near = torch.from_numpy(saved["near"].copy())
    common = torch.from_numpy(np.load(DATA / "ordinary/loss_weights.npy", allow_pickle=False))
    with np.load(FITS / "linear_fit_probes.npz", allow_pickle=False) as saved:
        coefficients = {name: saved[name].copy() for name in METHODS}
        probe = int(saved["critical_index"])
        assert np.array_equal(saved["targets"], targets.numpy().astype(np.float64))
    assert probe == fit_summary["critical_example_index"]
    with np.load(CORRECTION / "state_at_correction.npz", allow_pickle=False) as saved:
        probe_inputs = [torch.from_numpy(saved[key].copy()) for key in ("terrain", "state", "input_memory")]
        probe_memory = saved["output_memory"].copy()
    baseline_rows = read_scores(ROOT / metadata["scores"])
    comparisons = {"working_0.95": (source, baseline_rows)}
    references = {
        "original_fitness_winner": (original.SOURCE / "best_network_candidate.npy", original.SOURCE / "network/mask_2"),
        "existing_collection_winner": (INCUMBENTS / "best_collection_candidate.npy", INCUMBENTS / "scale_0.9"),
        "adam_ordinary": (DATA / "ordinary/candidate.npy", DATA / "ordinary"),
        "adam_near_x3": (DATA / "near_x3/candidate.npy", DATA / "near_x3"),
    }
    checks = {"working_0.95": verify_routes(baseline_rows, ROOT / metadata["routes"])}
    for name, (candidate_path, folder) in references.items():
        candidate = np.load(candidate_path, allow_pickle=False)
        environment = original.identity(candidate)
        assert all(environment[k] == v for k, v in identity.items() if k != "candidate_fingerprint")
        rows = read_scores(folder / "network.csv")
        checks[name] = verify_routes(rows, folder / "network_routes.json")
        comparisons[name] = (candidate, rows)
    cases = [(m, s) for m in range(6) for s in range(5)]
    def run_nn(rover, m, s, record, unused):
        with torch.no_grad():
            return udp.run_single_scenario(rover, m, s, record)
    exported_fits = {}
    for name in METHODS:
        folder = output / name
        folder.mkdir(exist_ok=True)
        beta = coefficients[name]
        assert beta.shape == (41,) and np.isfinite(beta).all()
        candidate = original.export(source, torch.tensor(beta[:40], dtype=torch.float32), torch.tensor(beta[40], dtype=torch.float32))
        path = folder / "candidate.npy"
        if path.exists():
            assert np.array_equal(candidate, np.load(path, allow_pickle=False))
        else:
            np.save(path, candidate)
        candidate = np.load(path, allow_pickle=False)
        controller = Rover(candidate.copy()).Control
        fit = measurements(controller.output.weight[1], controller.output.bias[1], features, targets, common, near, probe)
        with torch.no_grad():
            mode, turn, memory = controller(*probe_inputs)
            source_mode, _, source_memory = Rover(source.copy()).Control(*probe_inputs)
        assert torch.equal(mode, source_mode) and torch.equal(memory, source_memory)
        assert np.array_equal(memory.numpy(), probe_memory)
        fit["native_fixed_probe_turn_degrees"] = float(turn.item())*45
        fit["native_fixed_probe_target_error_degrees"] = abs(float(turn.item())-float(targets[probe]))*45
        assert abs(fit["native_fixed_probe_turn_degrees"]-fit["critical_turn_degrees"]) < .001
        if name.endswith("forced"):
            assert fit["native_fixed_probe_target_error_degrees"] < .01
        fit["candidate_fingerprint"] = fingerprint(candidate)
        exported_fits[name] = fit
        save_json(folder / "exported_fit.json", fit)
        print(f"Evaluating {name}: saved NN, all 30 actual journeys...", flush=True)
        rows = run_checkpointed(candidate, folder, cases, scenario_runner=run_nn, result_prefix="network")
        checks[name] = verify_routes(rows, folder / "network_routes.json")
        comparisons[name] = (candidate, rows)
        print(f"Completed {name}: fitness {np.mean([r['fitness'] for r in rows]):.9f}; collected {sum(r['collected'] for r in rows)}/30", flush=True)
    results, per_case = [], []
    for name, (candidate, rows) in comparisons.items():
        assert [(r["map"]-1, r["scenario"]-1) for r in rows] == cases
        results.append({"method": name, "fitness": float(np.mean([r["fitness"] for r in rows])),
                        "collected": sum(r["collected"] for r in rows), "scores_reused": name not in METHODS,
                        "candidate_fingerprint": fingerprint(candidate),
                        "map6_scenario3_collected": rows[27]["collected"], "map6_scenario3_fitness": rows[27]["fitness"]})
        per_case.extend({"method": name, **row, "difference_from_working": row["fitness"]-base["fitness"]}
                        for base, row in zip(baseline_rows, rows))
    winner = min(results, key=lambda r: r["fitness"])
    collection_winner = max(results, key=lambda r: (r["collected"], -r["fitness"]))
    np.save(output / "best_candidate.npy", comparisons[winner["method"]][0])
    np.save(output / "best_collection_candidate.npy", comparisons[collection_winner["method"]][0])
    original.write_csv(output / "comparison.csv", results)
    original.write_csv(output / "scenario_comparison.csv", per_case)
    summary = {"complete": True, **settings, "results": results, "exported_fits": exported_fits,
               "fitness_winner": winner["method"], "collection_winner": collection_winner["method"],
               "verification": checks, "new_journeys": 120, "minutes_this_invocation": (perf_counter()-start)/60,
               "note": "The equality fits one recorded source-rover observation. Changed steering changes earlier positions and memory; a new journey need not encounter that observation. These are exported float32 NNs with no teacher overrides. Known scenarios are evaluation cases, not held-out generalization tests."}
    save_json(output / "summary.json", summary)
    plot(output, results, comparisons)
    print(json.dumps({k: summary[k] for k in ("results", "fitness_winner", "collection_winner", "minutes_this_invocation")}, indent=2), flush=True)
    if sys.platform == "win32":
        import winsound
        winsound.MessageBeep()


def plot(output, results, comparisons):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from morphing_udp import SCENARIO_POSITIONS
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), layout="constrained")
    selected = [r for r in results if r["method"] in ("working_0.95", *METHODS)]
    labels = [r["method"].replace("_", "\n") for r in selected]
    bars = axes[0].bar(labels, [r["fitness"] for r in selected])
    for bar, row in zip(bars, selected):
        axes[0].text(bar.get_x()+bar.get_width()/2, bar.get_height(), f"{row['fitness']:.3f}\n{row['collected']}/30", ha="center", va="bottom")
    axes[0].axhline(min(r["fitness"] for r in results), color="green", linestyle="--", label="Best saved NN fitness")
    axes[0].set(ylabel="Mean fitness (lower is better)", ylim=(0, max(r["fitness"] for r in selected)*1.25), title="Complete native-network journeys: all 30 scenarios")
    axes[0].legend()
    metadata = json.loads(WORKING_BASELINE.with_suffix(".json").read_text())
    for name in ("working_0.95", *METHODS):
        routes_path = ROOT / metadata["routes"] if name == "working_0.95" else output / name / "network_routes.json"
        route = json.loads(routes_path.read_text())[5][2]
        axes[1].plot(route["x"], route["y"], label=name, alpha=.8)
        axes[1].scatter(route["x"][-1], route["y"][-1], s=30)
    target = np.asarray(SCENARIO_POSITIONS[5][2][2:4])
    axes[1].scatter(*target, marker="*", s=170, color="red", label="Sample")
    axes[1].invert_yaxis(); axes[1].set_aspect("equal", adjustable="datalim")
    axes[1].set(title="Map 6, Scenario 3: actual routes", xlabel="Map x", ylabel="Map y")
    axes[1].legend(fontsize=8)
    fig.savefig(output / "approach_fit_journeys.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
