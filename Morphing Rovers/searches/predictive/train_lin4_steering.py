"""Train lin4 and the steering output on fixed four-step teacher observations.

Earlier layers, recurrence weights, masks, activations and morph-output weights
stay fixed. Recorded previous memories are training inputs, not differentiable
sequences. Full evaluation journeys generate the network's own recurrent state.
"""

import argparse
import copy
import csv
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


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def recorded_input_hash():
    digest = hashlib.sha256()
    for path in sorted((REFERENCE / "cases").glob("*/*")):
        if path.name in ("observed_examples.npz", "student_vs_teacher.csv"):
            digest.update(str(path.relative_to(REFERENCE)).encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def prepare_inputs(candidate, output):
    """Capture what enters lin4, using the original recorded sensor inputs."""
    cache = output / "lin4_examples.npz"
    check_file = output / "input_verification.json"
    if cache.exists() and check_file.exists():
        with np.load(cache, allow_pickle=False) as saved:
            arrays = {key: saved[key].copy() for key in saved.files}
        return arrays, json.loads(check_file.read_text())
    controller = Rover(candidate.copy()).Control
    hidden_inputs, recurrence, source_features, targets, groups = [], [], [], [], []
    maximum_error = 0.
    captured = []
    def observe_lin4(module, inputs):
        captured.append(inputs[0].detach().clone())
    hook = controller.lin4.register_forward_pre_hook(observe_lin4)
    try:
        for case in range(30):
            m, s = divmod(case, 5)
            folder = REFERENCE / "cases" / f"map_{m+1}_scenario_{s+1}"
            with np.load(folder / "observed_examples.npz", allow_pickle=False) as saved:
                states = torch.from_numpy(saved["states"].copy())
                memories = torch.from_numpy(saved["input_memories"].copy())
                expected = torch.from_numpy(saved["features"].copy())
                teacher = saved["teacher_targets"].copy()
            with (folder / "student_vs_teacher.csv").open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            assert len(rows) == len(states) == len(expected)
            landscapes = []
            for row in rows:
                position = np.array([float(row["x"]), float(row["y"])])
                landscape, _ = udp.env.extract_local_view(position, np.radians(float(row["heading_degrees"])), m)
                landscapes.append(landscape)
            case_inputs = []
            for first in range(0, len(rows), 32):
                last = min(first+32, len(rows))
                captured.clear()
                with torch.no_grad():
                    _, _, features = controller(torch.stack(landscapes[first:last]).unsqueeze(1),
                                                states[first:last], memories[first:last])
                assert len(captured) == 1
                maximum_error = max(maximum_error, float((features-expected[first:last]).abs().max()))
                case_inputs.append(captured[0].numpy())
            assert maximum_error < 1e-4, "Reconstructed source features differ"
            hidden_inputs.append(np.concatenate(case_inputs))
            with torch.no_grad():
                recurrence.append(controller.recurr(memories).numpy())
            source_features.append(expected.numpy())
            targets.append(teacher)
            groups.append(np.full(len(rows), case, dtype=np.int64))
            print(f"Prepared lin4 inputs: {case+1}/30 cases", flush=True)
    finally:
        hook.remove()
    arrays = dict(zip(["hidden_inputs", "recurrence", "source_features", "targets", "case_ids"],
                      [np.concatenate(values) for values in [hidden_inputs, recurrence, source_features, targets, groups]]))
    assert arrays["hidden_inputs"].shape == arrays["recurrence"].shape == arrays["source_features"].shape == (len(arrays["targets"]),40)
    assert set(arrays["case_ids"]) == set(range(30)) and all(np.isfinite(a).all() for a in arrays.values())
    checks = {"examples": len(arrays["targets"]), "all_30_recorded_cases_reconstructed": True,
              "maximum_source_feature_error": maximum_error, "stored_source_memory_inputs": True,
              "no_new_teacher_labels_or_simulation_journeys_for_preparation": True}
    np.savez_compressed(cache, **arrays)
    save_json(check_file, checks)
    return arrays, checks


def export(candidate, hidden, weight, bias):
    rover, source = Rover(candidate.copy()), Rover(candidate.copy())
    with torch.no_grad():
        rover.Control.lin4.load_state_dict(hidden.state_dict())
        rover.Control.output.weight[1].copy_(weight)
        rover.Control.output.bias[1].copy_(bias)
    old = dict(source.Control.named_parameters())
    for name, parameter in rover.Control.named_parameters():
        if name.startswith("lin4."):
            continue
        if name in ("output.weight", "output.bias"):
            assert torch.equal(parameter[0], old[name][0])
        else:
            assert torch.equal(parameter, old[name]), name
    result = np.asarray(rover.chromosome)
    assert np.array_equal(result[:484], candidate[:484]) and np.array_equal(result[-7:], candidate[-7:])
    lower, upper = (np.asarray(b) for b in udp.get_bounds())
    assert np.isfinite(result).all() and np.all(result >= lower) and np.all(result <= upper)
    assert np.array_equal(result, np.asarray(Rover(result.copy()).chromosome))
    return result


def train(candidate, arrays, output):
    controller = Rover(candidate.copy()).Control
    hidden = copy.deepcopy(controller.lin4).requires_grad_(True)
    weight = torch.nn.Parameter(controller.output.weight[1].detach().clone())
    bias = torch.nn.Parameter(controller.output.bias[1].detach().clone())
    parameters = [*hidden.parameters(), weight, bias]
    assert sum(p.numel() for p in parameters) == 1681
    optimizer = torch.optim.Adam(parameters, lr=.0001)
    inputs = torch.from_numpy(arrays["hidden_inputs"])
    recurrence = torch.from_numpy(arrays["recurrence"])
    targets = torch.from_numpy(arrays["targets"])
    case_ids = arrays["case_ids"]
    counts = np.bincount(case_ids, minlength=30)
    weights = torch.tensor(1/(30*counts[case_ids]), dtype=torch.float32)
    history = []
    with torch.no_grad():
        starting_features = controller.activation5(hidden(inputs)+recurrence)
        feature_error = float((starting_features-torch.from_numpy(arrays["source_features"])).abs().max())
        assert feature_error < 1e-4
        expected_requests = controller.output(torch.from_numpy(arrays["source_features"]))[:,0] > 0
    for epoch in range(101):
        features = controller.activation5(hidden(inputs)+recurrence)
        raw = F.linear(features, weight.unsqueeze(0), bias.reshape(1)).flatten()
        loss = ((raw-targets).square()*weights).sum()
        if epoch % 5 == 0:
            with torch.no_grad():
                metrics = original.metrics(weight, bias, features, targets, weights)
                changed_requests = int(((controller.output(features)[:,0] > 0) != expected_requests).sum())
                history.append({"epoch": epoch, **metrics, "changed_recorded_morph_request_signs": changed_requests})
            print(f"Update {epoch}: raw MSE {metrics['raw_mse']:.6f}; turn MAE {metrics['turn_mae_degrees']:.2f} degrees", flush=True)
        if epoch == 100:
            break
        optimizer.zero_grad()
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in parameters)
        optimizer.step()
        with torch.no_grad():
            for parameter in parameters:
                parameter.clamp_(-100,100)
    assert history[-1]["changed_recorded_morph_request_signs"] == 0, "Changed teacher conditioning: relabel before treating these as current teacher targets"
    trial = export(candidate, hidden, weight, bias)
    path = output / "candidate.npy"
    if path.exists():
        assert np.array_equal(np.load(path, allow_pickle=False), trial), "Training replay differs"
    else:
        np.save(path, trial)
    original.write_csv(output / "training_history.csv", history)
    save_json(output / "fit.json", {**history[-1], "trainable_parameters": 1681,
                                    "maximum_initial_feature_error": feature_error,
                                    "training": "One-step recorded memory inputs; no backpropagation through time"})
    return trial


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--check-only", action="store_true", help="Prepare inputs and train; no new journeys")
    args = parser.parse_args()
    if args.output and args.resume:
        parser.error("Use --output or --resume")
    started = perf_counter()
    torch.set_num_threads(1)
    candidate = np.load(REFERENCE / "starting_candidate.npy", allow_pickle=False)
    settings = original.identity(candidate)
    prior_settings = json.loads((REFERENCE / "settings.json").read_text())
    assert all(prior_settings[k] == settings[k] for k in settings), "Source/environment differs"
    settings.update(learning_rate=.0001, updates=100, trainable_parameters=1681,
                    recorded_inputs_sha256=recorded_input_hash(),
                    runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    training="lin4 + steering row; fixed recorded source memory inputs")
    output = args.resume or args.output or original.PREDICTIVE_RESULTS / (
        "lin4_steering_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%fZ"))
    if args.resume:
        assert json.loads((output / "settings.json").read_text()) == settings
    else:
        output.mkdir(parents=True, exist_ok=False)
        save_json(output / "settings.json", settings)
    print("Results:", output, flush=True)
    arrays, _ = prepare_inputs(candidate, output)
    trial = train(candidate, arrays, output)
    print("Export verified: only lin4 and the steering row can change.", flush=True)
    if args.check_only:
        print("No journeys run. Continue with --resume", output, flush=True)
        return
    trial = np.load(output / "candidate.npy", allow_pickle=False)
    def run_nn(rover, m, s, record, unused):
        with torch.no_grad():
            return udp.run_single_scenario(rover, m, s, record)
    rows = run_checkpointed(trial, output, [(m,s) for m in range(6) for s in range(5)],
                            scenario_runner=run_nn, result_prefix="network")
    controls = {
        "starting_network": (candidate, read_scores(original.SOURCE / "network/mask_2/network.csv")),
        "output_only_100": (np.load(REFERENCE / "epoch_100/candidate.npy", allow_pickle=False), read_scores(REFERENCE / "epoch_100/network.csv")),
        "lin4_and_steering_100": (trial, rows),
    }
    results, comparisons = [], []
    for name, (design, scores) in controls.items():
        assert len(scores) == 30
        results.append({"method": name, "fitness": float(np.mean([r["fitness"] for r in scores])),
                        "collected": sum(r["collected"] for r in scores),
                        "candidate_fingerprint": fingerprint(design), "scores_reused": name != "lin4_and_steering_100"})
        for old, new in zip(controls["starting_network"][1], scores):
            assert (old["map"],old["scenario"]) == (new["map"],new["scenario"])
            comparisons.append({"method": name, **new, "fitness_change_from_start": new["fitness"]-old["fitness"]})
    winner = min(results, key=lambda r:r["fitness"])
    collection_winner = max(results, key=lambda r:(r["collected"],-r["fitness"]))
    np.save(output / "best_candidate.npy", controls[winner["method"]][0])
    np.save(output / "best_collection_candidate.npy", controls[collection_winner["method"]][0])
    original.write_csv(output / "comparison.csv", results)
    original.write_csv(output / "scenario_comparison.csv", comparisons)
    summary = {"complete": True, "results": results, "fitness_winner": winner["method"],
               "collection_winner": collection_winner["method"], "examples": len(arrays["targets"]),
               "trainable_parameters":1681, "minutes_this_invocation": (perf_counter()-started)/60,
               "note": "One-step imitation with recorded source memories. All parameters outside lin4 and "
                       "the steering output are fixed. Changed hidden features can alter morph commands despite "
                       "fixed morph-output weights. Fresh journeys use newly generated memory. "
                       "Known-case evaluation, not unseen-map validation."}
    save_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    if sys.platform == "win32":
        import winsound
        winsound.MessageBeep()


if __name__ == "__main__":
    main()
