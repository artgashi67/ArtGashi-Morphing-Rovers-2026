"""Compare fixed nonlinear example weights with a Tanh-to-Softsign change.

The two changes are tested separately. Reuse the verified ordinary 100-update
control; evaluate only the two new exported networks on all 30 scenarios.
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
from compare_all_mask_blends import fingerprint, read_scores, run_checkpointed
from morphing_udp import Rover, udp

REFERENCE = original.PREDICTIVE_RESULTS / "four_step_steering_20261106_144038_138607Z"


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def balanced_weights(case_ids, importance):
    """Each case has total weight 1/30, even after difficulty weighting."""
    weights = torch.empty_like(importance)
    for case in range(30):
        selected = torch.from_numpy(case_ids == case)
        weights[selected] = importance[selected] / (30 * importance[selected].sum())
        assert abs(float(weights[selected].sum()) - 1 / 30) < 1e-7
    assert torch.isfinite(weights).all() and bool((weights > 0).all())
    return weights


def activation_features(candidate, features, verification):
    """Recompute features with Softsign on the same recorded observations.

    Recorded input memory stays the source NN's memory. Fresh journeys use the
    new NN's own memory. No inverse activation or approximation is used here.
    """
    assert int(candidate[-1]) == 2, "This comparison requires source Tanh"
    alternative = candidate.copy()
    alternative[-1] = 4  # Existing challenge code: Softsign, immediately before output.
    controller = Rover(alternative.copy()).Control
    source_controller = Rover(candidate.copy()).Control
    transformed = torch.empty_like(features)
    maximum_error = 0.
    start = 0
    for case in range(30):
        m, s = divmod(case, 5)
        folder = REFERENCE / "cases" / f"map_{m+1}_scenario_{s+1}"
        with np.load(folder / "observed_examples.npz", allow_pickle=False) as saved:
            states, memories = saved["states"].copy(), saved["input_memories"].copy()
        import csv
        with (folder / "student_vs_teacher.csv").open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        landscapes = []
        for row in rows:
            position = np.array([float(row["x"]), float(row["y"])])
            landscape, _ = udp.env.extract_local_view(position, np.radians(float(row["heading_degrees"])), m)
            landscapes.append(landscape)
        for first in range(0, len(rows), 32):
            last = min(first+32, len(rows))
            with torch.no_grad():
                _, _, actual = controller(torch.stack(landscapes[first:last]).unsqueeze(1),
                                          torch.from_numpy(states[first:last]), torch.from_numpy(memories[first:last]))
            transformed[start+first:start+last] = actual
        # Check reconstructed sensor inputs against saved source-network features
        # at three positions per case, independently of the changed activation.
        for i in sorted({0, len(rows)//2, len(rows)-1}):
            row = rows[i]
            with torch.no_grad():
                _, _, actual = source_controller(landscapes[i], torch.from_numpy(states[i]), torch.from_numpy(memories[i]))
            error = float((actual.flatten() - features[start+i]).abs().max())
            maximum_error = max(maximum_error, error)
        start += len(rows)
    assert start == len(features) and maximum_error < 1e-4
    # Teacher advice was conditioned on the original NN's morph request. Keep
    # those targets only if the activation change preserves that request sign
    # at EVERY saved observation. Fresh rollouts still recalculate all outputs.
    with torch.no_grad():
        old_requests = source_controller.output(features)[:, 0] > 0
        new_requests = controller.output(transformed)[:, 0] > 0
    assert torch.equal(old_requests, new_requests), "Relabel teacher targets for changed morph requests"
    verification.update(sensor_input_source_feature_checks=90,
                        maximum_reconstructed_source_feature_error=maximum_error,
                        alternative_features_recomputed_from_recorded_sensor_inputs=True,
                        all_recorded_morph_request_signs_preserved=True)
    return alternative, transformed


def fit(candidate, features, targets, weights, ordinary_weights, folder):
    controller = Rover(candidate.copy()).Control
    weight = torch.nn.Parameter(controller.output.weight[1].detach().clone())
    bias = torch.nn.Parameter(controller.output.bias[1].detach().clone())
    optimizer = torch.optim.Adam([weight, bias], lr=.0001)
    history = []
    for epoch in range(101):
        if epoch % 5 == 0:
            measured = original.metrics(weight, bias, features, targets, ordinary_weights)
            with torch.no_grad():
                raw = F.linear(features, weight.unsqueeze(0), bias.reshape(1)).flatten()
                measured["training_objective"] = float(((raw-targets).square()*weights).sum())
            history.append({"epoch": epoch, **measured})
        if epoch == 100:
            break
        raw = F.linear(features, weight.unsqueeze(0), bias.reshape(1)).flatten()
        loss = ((raw-targets).square()*weights).sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            weight.clamp_(-100, 100)
            bias.clamp_(-100, 100)
    result = original.export(candidate, weight, bias)
    folder.mkdir(exist_ok=True)
    path = folder / "candidate.npy"
    if path.exists():
        assert np.array_equal(np.load(path, allow_pickle=False), result)
    else:
        np.save(path, result)
    original.write_csv(folder / "training_history.csv", history)
    save_json(folder / "fit.json", history[-1])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--check-only", action="store_true", help="Prepare and verify training; no new journeys")
    args = parser.parse_args()
    if args.output and args.resume:
        parser.error("Use --output or --resume")
    started = perf_counter()
    torch.set_num_threads(1)
    candidate = np.load(REFERENCE / "starting_candidate.npy", allow_pickle=False)
    prior_settings = json.loads((REFERENCE / "settings.json").read_text())
    prior = json.loads((REFERENCE / "summary.json").read_text())
    source_identity = original.identity(candidate)
    assert all(source_identity[k] == prior_settings[k] for k in source_identity), "Reference environment/source changed"
    assert prior_settings["learning_rate"] == .0001 and 100 in prior_settings["checkpoints"]
    dataset = REFERENCE / "training_examples.npz"
    settings = {**source_identity, "examples_sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
                "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "learning_rate": .0001, "updates": 100, "difficulty": "abs(source_clipped_command-target)/2",
                "importance": "0.1+0.9*difficulty**2; fixed before training; normalize within each case",
                "activation_change": "final Tanh (2) to Softsign (4); stored source input memory",
                "reference_run": str(REFERENCE)}
    output = args.resume or args.output or original.PREDICTIVE_RESULTS / (
        "nonlinear_influence_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%fZ"))
    if args.resume:
        assert json.loads((output / "settings.json").read_text()) == settings
    else:
        output.mkdir(parents=True, exist_ok=False)
        save_json(output / "settings.json", settings)
    print("Results:", output, flush=True)
    with np.load(dataset, allow_pickle=False) as saved:
        features = torch.from_numpy(saved["features"].copy())
        targets = torch.from_numpy(saved["teacher_targets"].copy())
        commands = torch.from_numpy(saved["student_commands"].copy())
        case_ids = saved["case_ids"].copy()
    assert features.shape == (len(targets), 40) and set(case_ids) == set(range(30))
    ordinary = balanced_weights(case_ids, torch.ones_like(targets))
    verification = {"same_source_candidate_and_examples": True, "same_library_versions_and_physics": True}
    # Replay cheap ordinary training to validate cached control equivalence;
    # its 30 journey scores can then be reused without repeating simulations.
    control_folder = output / "ordinary_control"
    control = fit(candidate, features, targets, ordinary, ordinary, control_folder)
    assert np.array_equal(control, np.load(REFERENCE / "epoch_100/candidate.npy", allow_pickle=False))
    verification["ordinary_training_reproduces_cached_control_exactly"] = True
    difficulty = (commands - targets).abs() / 2
    importance = .1 + .9 * difficulty.square()
    weighted = balanced_weights(case_ids, importance)
    np.savez_compressed(output / "example_weights.npz", case_ids=case_ids,
                        difficulty=difficulty.numpy(), importance=importance.numpy(), loss_weights=weighted.numpy())
    alternative, transformed = activation_features(candidate, features, verification)
    experiments = [
        ("weighted_examples", candidate, features, weighted),
        ("softsign_activation", alternative, transformed, ordinary),
    ]
    candidates = {"starting_network": candidate, "ordinary_control": control}
    for name, initial, inputs, weights in experiments:
        candidates[name] = fit(initial, inputs, targets, weights, ordinary, output / name)
        assert np.array_equal(candidates[name][:484], candidate[:484])
    save_json(output / "verification.json", verification)
    print("Setup OK: ordinary control reproduced; activation features checked; both candidates round-trip and satisfy bounds.", flush=True)
    if args.check_only:
        print("No new journey evaluations. Continue using --resume", output, flush=True)
        return
    baseline_rows = read_scores(original.SOURCE / "network/mask_2/network.csv")
    control_rows = read_scores(REFERENCE / "epoch_100/network.csv")
    rows_by_method = {"starting_network": baseline_rows, "ordinary_control": control_rows}
    cases = [(m, s) for m in range(6) for s in range(5)]
    def run_nn(rover, m, s, record, unused):
        with torch.no_grad():
            return udp.run_single_scenario(rover, m, s, record)
    for name, _, _, _ in experiments:
        print("Evaluating", name, "on all 30 complete NN journeys...", flush=True)
        rows_by_method[name] = run_checkpointed(candidates[name], output / name, cases,
                                               scenario_runner=run_nn, result_prefix="network")
    results = []
    comparisons = []
    for name, rows in rows_by_method.items():
        assert len(rows) == 30 and [(r["map"]-1,r["scenario"]-1) for r in rows] == cases
        results.append({"method": name, "fitness": float(np.mean([r["fitness"] for r in rows])),
                        "collected": sum(r["collected"] for r in rows),
                        "candidate_fingerprint": fingerprint(candidates[name]),
                        "scores_reused": name in ("starting_network", "ordinary_control")})
        for old, new in zip(baseline_rows, rows):
            comparisons.append({"method": name, **new, "fitness_change": new["fitness"]-old["fitness"]})
    winner = min(results, key=lambda r:r["fitness"])
    collection_winner = max(results, key=lambda r:(r["collected"],-r["fitness"]))
    np.save(output / "best_candidate.npy", candidates[winner["method"]])
    np.save(output / "best_collection_candidate.npy", candidates[collection_winner["method"]])
    original.write_csv(output / "comparison.csv", results)
    original.write_csv(output / "scenario_comparison.csv", comparisons)
    summary = {"complete": True, "results": results, "fitness_winner": winner["method"],
               "collection_winner": collection_winner["method"], "examples": len(targets),
               "minutes_this_invocation": (perf_counter()-started)/60,
               "note": "One setting per method on the 30 known training scenarios; no unseen-map validation. "
                       "Weighted importance is frozen source disagreement, not measured terrain difficulty. "
                       "Activation also changes recurrent memory and can affect morph requests on fresh journeys."}
    save_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    if sys.platform == "win32":
        import winsound
        winsound.MessageBeep()


if __name__ == "__main__":
    main()
