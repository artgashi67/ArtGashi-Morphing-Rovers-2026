"""Evaluate the directly fitted steering output on all 30 actual NN journeys.

Only insert the diagnostic's 40 steering weights and one bias. No new training,
teacher steering overrides, mask changes or hidden-layer changes are performed.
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
from morphing_udp import Rover, udp

REFERENCE = original.PREDICTIVE_RESULTS / "four_step_steering_20261106_144038_138607Z"
DIAGNOSTIC = original.PREDICTIVE_RESULTS / "steering_fit_diagnostic_20261110_172433_726593Z"


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if args.output and args.resume:
        parser.error("Use --output or --resume")
    started = perf_counter()
    torch.set_num_threads(1)
    source = np.load(REFERENCE / "starting_candidate.npy", allow_pickle=False)
    prior_settings = json.loads((REFERENCE / "settings.json").read_text())
    environment = original.identity(source)
    assert all(prior_settings[k] == environment[k] for k in environment), "Reference source/environment differs"
    diagnostic = json.loads((DIAGNOSTIC / "summary.json").read_text())
    dataset = REFERENCE / "training_examples.npz"
    dataset_hash = hashlib.sha256(dataset.read_bytes()).hexdigest()
    assert dataset_hash == diagnostic["dataset_sha256"]
    with np.load(dataset, allow_pickle=False) as saved:
        features = torch.from_numpy(saved["features"].copy())
        targets = torch.from_numpy(saved["teacher_targets"].copy())
        case_ids = saved["case_ids"].copy()
    with np.load(DIAGNOSTIC / "fit_coefficients.npz", allow_pickle=False) as saved:
        coefficients = saved["coefficients"].copy()
        assert np.array_equal(saved["case_ids"], case_ids)
        assert np.array_equal(saved["targets"], targets.numpy())
    assert coefficients.shape == (41,) and np.isfinite(coefficients).all()
    assert np.max(abs(coefficients)) <= 100
    weights = 1 / (30 * np.bincount(case_ids, minlength=30)[case_ids])
    design = np.column_stack([features.numpy().astype(np.float64), np.ones(len(targets))])
    raw = design @ coefficients
    ideal_mse = float(np.sum(weights * (raw-targets.numpy())**2))
    assert abs(ideal_mse - diagnostic["least_squares_raw_mse"]) < 1e-10
    normal_residual = float(np.max(abs(design.T @ (weights*(raw-targets.numpy())))))
    assert normal_residual < 1e-8
    # Controller parameters are float32: measure the actual exported values,
    # rather than reporting only the double-precision solver's ideal fit.
    trial = original.export(source, torch.tensor(coefficients[:40], dtype=torch.float32),
                            torch.tensor(coefficients[40], dtype=torch.float32))
    trial_rover = Rover(trial.copy())
    fit = original.metrics(trial_rover.Control.output.weight[1], trial_rover.Control.output.bias[1],
                           features, targets, torch.tensor(weights, dtype=torch.float32))
    assert abs(fit["raw_mse"]-ideal_mse) < 2e-6
    settings = {**environment, "dataset_sha256": dataset_hash,
                "coefficient_file_sha256": hashlib.sha256((DIAGNOSTIC / "fit_coefficients.npz").read_bytes()).hexdigest(),
                "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "trial_fingerprint": fingerprint(trial), "changed_parameters": 41,
                "fit": "Direct scenario-balanced raw-MSE least squares, frozen features"}
    output = args.resume or args.output or original.PREDICTIVE_RESULTS / (
        "least_squares_control_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%fZ"))
    if args.resume:
        assert json.loads((output / "settings.json").read_text()) == settings
        assert np.array_equal(np.load(output / "candidate.npy", allow_pickle=False), trial)
    else:
        output.mkdir(parents=True, exist_ok=False)
        save_json(output / "settings.json", settings)
        np.save(output / "candidate.npy", trial)
    print("Results:", output, flush=True)
    save_json(output / "fit.json", {**fit, "double_precision_raw_mse": ideal_mse,
                                    "maximum_normal_equation_residual": normal_residual})
    # Drive with the saved and reloaded exported chromosome itself.
    trial = np.load(output / "candidate.npy", allow_pickle=False)
    assert fingerprint(trial) == settings["trial_fingerprint"]
    cases = [(m, s) for m in range(6) for s in range(5)]
    def run_nn(rover, m, s, record, unused):
        with torch.no_grad():
            return udp.run_single_scenario(rover, m, s, record)
    print("Export checks passed. Evaluating the saved least-squares NN on 30 scenarios...", flush=True)
    rows = run_checkpointed(trial, output, cases, scenario_runner=run_nn, result_prefix="network")
    comparisons = {
        "starting_network": (source, read_scores(original.SOURCE / "network/mask_2/network.csv")),
        "adam_100": (np.load(REFERENCE / "epoch_100/candidate.npy", allow_pickle=False), read_scores(REFERENCE / "epoch_100/network.csv")),
        "least_squares": (trial, rows),
    }
    results, by_case = [], []
    for name, (candidate, scores) in comparisons.items():
        assert len(scores) == 30 and [(r["map"]-1, r["scenario"]-1) for r in scores] == cases
        results.append({"method": name, "fitness": float(np.mean([r["fitness"] for r in scores])),
                        "collected": sum(r["collected"] for r in scores),
                        "candidate_fingerprint": fingerprint(candidate), "scores_reused": name != "least_squares"})
        for baseline, measured in zip(comparisons["starting_network"][1], scores):
            by_case.append({"method": name, **measured,
                            "fitness_change_from_start": measured["fitness"]-baseline["fitness"]})
    winner = min(results, key=lambda r:r["fitness"])
    collection_winner = max(results, key=lambda r:(r["collected"],-r["fitness"]))
    np.save(output / "best_candidate.npy", comparisons[winner["method"]][0])
    np.save(output / "best_collection_candidate.npy", comparisons[collection_winner["method"]][0])
    original.write_csv(output / "comparison.csv", results)
    original.write_csv(output / "scenario_comparison.csv", by_case)
    summary = {"complete": True, "results": results, "fitness_winner": winner["method"],
               "collection_winner": collection_winner["method"], "exported_fit": fit,
               "minutes_this_invocation": (perf_counter()-started)/60,
               "note": "Actual NN steering with only 41 output parameters changed; masks, activations, "
                       "hidden and recurrent weights fixed. Same 30 known cases supply labels and evaluation; "
                       "not unseen-map validation. Lower copying MSE does not establish better journey fitness."}
    save_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    if sys.platform == "win32":
        import winsound
        winsound.MessageBeep()


if __name__ == "__main__":
    main()
