"""Scale only the second convolution on independent copies of the 0.95 rover.

Compare 0.9 and 1.1 against saved working, fitness and collection references.
Export checks and fixed-observation diagnostics precede 30 actual NN journeys
per trial. No training or teacher overrides; each journey carries its own memory.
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
from _paths import ROOT, WORKING_BASELINE
from compare_all_mask_blends import fingerprint, read_scores, run_checkpointed
from test_merged_sigmoid_scales import TRACE, verify_routes, save_json
from trace_feature_pairs import record_forward, saturation
from morphing_udp import Rover, udp

SCOPE = {"conv2.weight", "conv2.bias"}
COLLECTION_REFERENCE = original.PREDICTIVE_RESULTS / "merged_sigmoid_scales_20261111_172834_700308Z"


def scaled_candidate(source, scale):
    """Multiplying kernel weights AND bias scales the whole conv2 response."""
    rover = Rover(source.copy())
    before = {name: value.detach().clone() for name, value in rover.Control.named_parameters()}
    with torch.no_grad():
        rover.Control.conv2.weight.mul_(scale)
        rover.Control.conv2.bias.mul_(scale)
    candidate = np.asarray(rover.chromosome).copy()
    lower, upper = (np.asarray(bound) for bound in udp.get_bounds())
    assert np.isfinite(candidate).all() and np.all(candidate >= lower) and np.all(candidate <= upper)
    assert np.array_equal(candidate[:484], source[:484])
    assert np.array_equal(candidate[-7:], source[-7:])
    reloaded = Rover(candidate.copy())
    assert np.array_equal(candidate, np.asarray(reloaded.chromosome))
    changed = {}
    for name, value in reloaded.Control.named_parameters():
        expected = before[name]*scale if name in SCOPE else before[name]
        assert torch.equal(value, expected), name
        count = int(torch.count_nonzero(value != before[name]).item())
        if count:
            assert name in SCOPE
            changed[name] = count
    return candidate, changed


def inspect_observations(source, candidate, scale):
    """Same ten selected observations for each candidate, not new trajectories."""
    base = Rover(source.copy()).Control
    trial = Rover(candidate.copy()).Control
    fractions = []
    maximum_error = 0.
    for pair in range(1, 6):
        with np.load(TRACE / f"pair_{pair}_stages.npz", allow_pickle=False) as saved:
            for side in ("a", "b"):
                inputs = [torch.from_numpy(saved[f"{side}_{key}"].copy()) for key in
                          ("terrain_input", "state_input", "memory_input")]
                with torch.no_grad():
                    reference = record_forward(base, *inputs)
                    measured = record_forward(trial, *inputs)
                    mode, turn, memory = trial(*inputs)
                assert np.array_equal(measured["final_features"], memory.numpy())
                assert np.array_equal(measured["steering"], turn.numpy())
                assert np.array_equal(measured["raw_output"][:, 0], mode.numpy())
                assert np.array_equal(measured["pool1"], reference["pool1"])
                expected = reference["conv2_raw"]*scale
                error = float(np.max(abs(measured["conv2_raw"]-expected)))
                maximum_error = max(maximum_error, error)
                assert np.allclose(measured["conv2_raw"], expected, atol=1e-5, rtol=2e-5)
                fractions.append(saturation("conv2_hardtanh", measured)["low_slope_fraction"])
    return {"conv2_scale": scale, "selected_observations": 10,
            "clipped_fraction": float(np.mean(fractions)), "maximum_conv2_scaling_error": maximum_error,
            "native_forward_matches": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scales", type=float, nargs="+", default=[.9, 1.1])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if args.output and args.resume:
        parser.error("Use --output or --resume")
    if not all(np.isfinite(s) and s > 0 and s != 1 for s in args.scales) or len(set(args.scales)) != len(args.scales):
        parser.error("Trial scales must be distinct positive finite numbers other than 1")
    start = perf_counter()
    torch.set_num_threads(1)
    source = np.load(WORKING_BASELINE, allow_pickle=False)
    metadata = json.loads(WORKING_BASELINE.with_suffix(".json").read_text())
    environment = original.identity(source)
    assert metadata["candidate_fingerprint"] == fingerprint(source)
    assert metadata["file_sha256"] == hashlib.sha256(WORKING_BASELINE.read_bytes()).hexdigest()
    assert np.array_equal(source, np.load(ROOT / metadata["source_candidate"], allow_pickle=False))
    assert all(metadata["settings"][key] == value for key, value in environment.items() if key != "candidate_fingerprint")
    prior = json.loads((COLLECTION_REFERENCE / "settings.json").read_text())
    assert all(prior[key] == value for key, value in environment.items() if key != "candidate_fingerprint")
    unit, unchanged = scaled_candidate(source, 1.)
    assert np.array_equal(unit, source) and not unchanged
    reference = original.PREDICTIVE_RESULTS / "four_step_steering_20261106_144038_138607Z"
    original_candidate = np.load(reference / "starting_candidate.npy", allow_pickle=False)
    collection_candidate = np.load(COLLECTION_REFERENCE / "best_collection_candidate.npy", allow_pickle=False)
    comparisons = {
        "original_fitness_winner": (original_candidate, read_scores(original.SOURCE / "network/mask_2/network.csv")),
        "working_0.95": (source, read_scores(ROOT / metadata["scores"])),
        "existing_collection_winner": (collection_candidate, read_scores(COLLECTION_REFERENCE / "scale_0.9/network.csv")),
    }
    # Only references with matching candidate fingerprints and complete journeys qualify.
    old_summary = json.loads((COLLECTION_REFERENCE / "summary.json").read_text())
    for name, (candidate, rows) in comparisons.items():
        assert len(rows) == 30
        expected = metadata if name == "working_0.95" else next(
            r for r in old_summary["results"] if r["candidate_fingerprint"] == fingerprint(candidate))
        assert abs(np.mean([r["fitness"] for r in rows])-expected["fitness"]) < 1e-12
        assert sum(r["collected"] for r in rows) == expected["collected"]
    settings = {**environment, "parameter_scope": sorted(SCOPE), "scales": args.scales,
                "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "working_metadata_sha256": hashlib.sha256(WORKING_BASELINE.with_suffix(".json").read_bytes()).hexdigest(),
                "training": False, "teacher_override": False}
    output = args.resume or args.output or original.PREDICTIVE_RESULTS / (
        "conv2_scales_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%fZ"))
    if args.resume:
        assert json.loads((output / "settings.json").read_text()) == settings
    else:
        output.mkdir(parents=True, exist_ok=False)
        save_json(output / "settings.json", settings)
    print("Results:", output, flush=True)
    print("Reusing verified working baseline and existing winners; only conv2 trials need journeys.", flush=True)
    snapshots = [inspect_observations(source, unit, 1.)]
    checks = {}
    cases = [(m, s) for m in range(6) for s in range(5)]
    def run_nn(rover, m, s, record, unused):
        with torch.no_grad():
            return udp.run_single_scenario(rover, m, s, record)
    for scale in args.scales:
        name = f"conv2_{scale:g}"
        folder = output / name
        folder.mkdir(exist_ok=True)
        candidate, changed = scaled_candidate(source, scale)
        if (folder / "candidate.npy").exists():
            assert np.array_equal(np.load(folder / "candidate.npy", allow_pickle=False), candidate)
        else:
            np.save(folder / "candidate.npy", candidate)
        candidate = np.load(folder / "candidate.npy", allow_pickle=False)
        snapshots.append(inspect_observations(source, candidate, scale))
        save_json(output / "snapshot_checks.json", snapshots)
        print(f"conv2 scale {scale:g}: export and forward checks passed; evaluating 30 NN journeys...", flush=True)
        rows = run_checkpointed(candidate, folder, cases, scenario_runner=run_nn, result_prefix="network")
        checks[name] = {"changed_parameters": changed, **verify_routes(rows, folder / "network_routes.json")}
        comparisons[name] = (candidate, rows)
    results, per_case = [], []
    working_rows = comparisons["working_0.95"][1]
    original_rows = comparisons["original_fitness_winner"][1]
    for name, (candidate, rows) in comparisons.items():
        assert [(r["map"]-1, r["scenario"]-1) for r in rows] == cases
        results.append({"method": name, "fitness": float(np.mean([r["fitness"] for r in rows])),
                        "collected": sum(r["collected"] for r in rows), "candidate_fingerprint": fingerprint(candidate),
                        "scores_reused": name not in checks})
        per_case.extend({"method": name, **r, "difference_from_working": r["fitness"]-a["fitness"],
                         "difference_from_fitness_winner": r["fitness"]-b["fitness"]}
                        for a, b, r in zip(working_rows, original_rows, rows))
    winner = min(results, key=lambda r: r["fitness"])
    collection_winner = max(results, key=lambda r: (r["collected"], -r["fitness"]))
    np.save(output / "best_candidate.npy", comparisons[winner["method"]][0])
    np.save(output / "best_collection_candidate.npy", comparisons[collection_winner["method"]][0])
    original.write_csv(output / "comparison.csv", results)
    original.write_csv(output / "scenario_comparison.csv", per_case)
    summary = {"complete": True, "results": results, "fitness_winner": winner["method"],
               "collection_winner": collection_winner["method"], "snapshot_checks": snapshots,
               "verification": checks, "minutes_this_invocation": (perf_counter()-start)/60,
               "note": "Only conv2 weights and biases scaled on the fixed 0.95 working rover. Existing masks, "
                       "activation choices and other parameters retained. Fixed snapshots are ten selected source "
                       "observations, not a representative estimate. Actual NN journeys evolve their own state/memory. "
                       "Thirty known scenarios, not unseen-map validation; less clipping need not improve fitness."}
    save_json(output / "summary.json", summary)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), layout="constrained")
    axes[0].bar([f"{r['conv2_scale']:g}" for r in snapshots], [r["clipped_fraction"]*100 for r in snapshots])
    axes[0].set(title="Conv2 Hardtanh: ten selected observations", xlabel="conv2 scale on 0.95 working rover", ylabel="Clipped values (%)", ylim=(0, 100))
    labels = ["Original", "Working 0.95", "21-sample NN"]+[f"conv2 x{s:g}" for s in args.scales]
    bars = axes[1].bar(labels, [r["fitness"] for r in results])
    for bar, row in zip(bars, results):
        axes[1].text(bar.get_x()+bar.get_width()/2, bar.get_height(), f"{row['fitness']:.3f}\n{row['collected']}/30", ha="center", va="bottom")
    axes[1].set(title="Actual NN journeys: lower fitness is better", ylabel="Mean fitness", ylim=(0, max(r["fitness"] for r in results)*1.25))
    axes[1].tick_params(axis="x", labelrotation=20)
    fig.savefig(output / "conv2_scales.png", dpi=140)
    plt.close(fig)
    print(json.dumps({k: summary[k] for k in ("results", "fitness_winner", "collection_winner", "minutes_this_invocation")}, indent=2), flush=True)
    if sys.platform == "win32":
        import winsound
        winsound.MessageBeep()


if __name__ == "__main__":
    main()
