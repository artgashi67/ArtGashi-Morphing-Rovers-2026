"""Compare recorded-memory lin4 fitting with truncated sequence training.

Same working rover, labels, loss weights, 1,681 parameters and 100 Adam updates.
The sequence arm carries its own memory over each full recorded case, detaching
it every 16 movements. Sensor observations and labels remain recorded inputs.
Each saved network then receives 30 complete native simulation journeys.
"""

import argparse
import copy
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
import train_lin4_steering as lin4_export
from _paths import ROOT, PREDICTIVE_RESULTS, WORKING_BASELINE
from compare_all_mask_blends import fingerprint, read_scores, run_checkpointed
from compare_approach_weighting import INCUMBENTS
from test_merged_sigmoid_scales import verify_routes
from morphing_udp import Rover, Record, udp

DATA = PREDICTIVE_RESULTS / "approach_weighting_20261112_155222_045021Z"
METHODS = ("recorded_memory", "sequence_memory")


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def prepare(source, output, data, baseline_rows, baseline_routes):
    """Replay source NN without teacher calls; capture exact inputs to lin4."""
    chunks, group_chunks, checks = [], [], []
    for case, row in enumerate(baseline_rows):
        m, s = divmod(case, 5)
        indices = np.flatnonzero(data["case_ids"] == case)
        folder = output / "inputs" / f"map_{m+1}_scenario_{s+1}"
        folder.mkdir(parents=True, exist_ok=True)
        path, check_path = folder / "hidden_inputs.npy", folder / "verification.json"
        if path.exists() and check_path.exists():
            values = np.load(path, allow_pickle=False)
            check = json.loads(check_path.read_text())
            assert check["input_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        else:
            rover, record, hidden = Rover(source.copy()), Record(), []
            calls = 0
            def before_hidden(module, inputs):
                hidden.append(inputs[0].detach().reshape(40).numpy().copy())
            def observe(controller, inputs, result):
                nonlocal calls
                index = indices[calls]
                assert np.array_equal(inputs[1].detach().reshape(9).numpy(), data["states"][index])
                assert np.array_equal(inputs[2].detach().reshape(40).numpy(), data["input_memories"][index])
                assert np.array_equal(result[2].detach().reshape(40).numpy(), data["features"][index])
                calls += 1
            handles = [rover.Control.lin4.register_forward_pre_hook(before_hidden),
                       rover.Control.register_forward_hook(observe)]
            try:
                with torch.no_grad():
                    udp.run_single_scenario(rover, m, s, record)
            finally:
                for handle in handles:
                    handle.remove()
            assert calls == len(indices)
            for field in ("x", "y", "direction", "mode", "mode_efficiency"):
                assert np.array_equal(record[m][s][field], baseline_routes[m][s][field])
            assert np.array_equal(np.asarray(rover.chromosome), source)
            values = np.asarray(hidden, dtype=np.float32)
            np.save(path, values)
            check = {"map": m+1, "scenario": s+1, "examples": calls,
                     "all_recorded_state_memory_features_and_route_fields_match_exactly": True,
                     "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            save_json(check_path, check)
            print(f"Captured exact pre-lin4 inputs: {case+1}/30", flush=True)
        assert values.shape == (len(indices), 40) and np.isfinite(values).all()
        chunks.append(values)
        group_chunks.append(indices)
        checks.append(check)
    order = np.concatenate(group_chunks)
    assert np.array_equal(order, np.arange(len(data["targets"])))
    hidden = np.concatenate(chunks)
    np.save(output / "hidden_inputs.npy", hidden)
    save_json(output / "input_verification.json", checks)
    return hidden


def padded_cases(hidden, data):
    """Thirty parallel case streams; padding has zero loss and zero gradient."""
    counts = np.bincount(data["case_ids"], minlength=30)
    length = int(counts.max())
    result = {key: torch.zeros((30, length, width), dtype=torch.float32)
              for key, width in (("hidden", 40), ("memories", 40), ("features", 40))}
    result.update(targets=torch.zeros(30, length), weights=torch.zeros(30, length),
                  valid=torch.zeros(30, length, dtype=torch.bool))
    for case, count in enumerate(counts):
        take = data["case_ids"] == case
        for key, values in (("hidden", hidden), ("memories", data["input_memories"]), ("features", data["features"])):
            result[key][case, :count] = torch.from_numpy(values[take])
        result["targets"][case, :count] = torch.from_numpy(data["targets"][take])
        result["weights"][case, :count] = 1/(30*int(count))
        result["valid"][case, :count] = True
        assert np.count_nonzero(take) == count
        assert not np.any(data["input_memories"][take][0]), "Each case must reset memory"
    assert abs(float(result["weights"].sum())-1) < 1e-6
    assert torch.allclose(result["weights"].sum(1), torch.full((30,), 1/30))
    return result


def predict(hidden_layer, recurrence, activation, weight, bias, batch, sequence, span, backward=False):
    """One full pass. Backprop blocks, but carry current memory across blocks."""
    memory = batch["memories"][:, 0].clone()
    outputs, feature_chunks = [], []
    length = batch["targets"].shape[1]
    for first in range(0, length, span):
        raw_chunk, features_chunk = [], []
        for t in range(first, min(first+span, length)):
            previous = memory if sequence else batch["memories"][:, t]
            features = activation(hidden_layer(batch["hidden"][:, t])+recurrence(previous))
            raw_chunk.append(F.linear(features, weight.reshape(1, 40), bias.reshape(1)).flatten())
            features_chunk.append(features)
            if sequence:
                memory = features
        raw = torch.stack(raw_chunk, dim=1)
        features = torch.stack(features_chunk, dim=1)
        if backward:
            stop = first+raw.shape[1]
            loss = ((raw-batch["targets"][:, first:stop]).square()*batch["weights"][:, first:stop]).sum()
            loss.backward()
        outputs.append(raw.detach())
        feature_chunks.append(features.detach())
        # Values pass into the next block, but its loss cannot backpropagate
        # farther than the block's 16 steps. Case streams never share memory.
        memory = memory.detach()
    return torch.cat(outputs, dim=1), torch.cat(feature_chunks, dim=1)


def measure(raw, features, controller, batch):
    error = raw.clamp(-1, 1)-batch["targets"]
    mode = controller.output(features)[..., 0] > 0
    baseline_mode = controller.output(batch["features"])[..., 0] > 0
    return {"raw_mse": float(((raw-batch["targets"]).square()*batch["weights"]).sum()),
            "command_mse": float((error.square()*batch["weights"]).sum()),
            "turn_mae_degrees": float((error.abs()*batch["weights"]).sum())*45,
            "changed_recorded_morph_request_signs": int(((mode != baseline_mode)&batch["valid"]).sum())}


def verify_gradient_path(controller, batch):
    """A future steering error must reach an earlier generated memory."""
    hidden = copy.deepcopy(controller.lin4).requires_grad_(True)
    h0 = controller.activation5(hidden(batch["hidden"][:1, 0])+controller.recurr(batch["memories"][:1, 0]))
    h1 = controller.activation5(hidden(batch["hidden"][:1, 1])+controller.recurr(h0))
    raw = F.linear(h1, controller.output.weight[1:2], controller.output.bias[1:2]).sum()
    gradient = torch.autograd.grad(raw, h0)[0]
    norm = float(gradient.norm())
    assert np.isfinite(norm) and norm > 0
    return {"future_steering_to_previous_generated_memory_gradient_norm": norm,
            "forward_carries_current_memory_between_blocks": True,
            "gradients_detached_only_at_block_boundaries": True}


def train(source, batch, output, method, settings):
    controller = Rover(source.copy()).Control
    hidden = copy.deepcopy(controller.lin4).requires_grad_(True)
    weight = torch.nn.Parameter(controller.output.weight[1].detach().clone())
    bias = torch.nn.Parameter(controller.output.bias[1].detach().clone())
    parameters = [*hidden.parameters(), weight, bias]
    assert sum(p.numel() for p in parameters) == 1681
    optimizer = torch.optim.Adam(parameters, lr=settings["learning_rate"])
    sequence = method == "sequence_memory"
    history = []
    for update in range(settings["updates"]+1):
        with torch.no_grad():
            raw, features = predict(hidden, controller.recurr, controller.activation5, weight, bias,
                                    batch, sequence, settings["truncation"])
            values = measure(raw, features, controller, batch)
        assert all(np.isfinite(v) for v in values.values())
        if update % 20 == 0 or update == settings["updates"]:
            history.append({"update": update, **values})
            print(f"{method}: update {update}/{settings['updates']} | raw MSE {values['raw_mse']:.6f} | turn MAE {values['turn_mae_degrees']:.2f} degrees | changed morph signs {values['changed_recorded_morph_request_signs']}", flush=True)
        if update == settings["updates"]:
            break
        optimizer.zero_grad()
        predict(hidden, controller.recurr, controller.activation5, weight, bias,
                batch, sequence, settings["truncation"], backward=True)
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in parameters)
        norm = torch.nn.utils.clip_grad_norm_(parameters, settings["gradient_clip"])
        assert torch.isfinite(norm)
        optimizer.step()
        with torch.no_grad():
            for parameter in parameters:
                parameter.clamp_(-100, 100)
        if history[-1]["update"] == update:
            history[-1]["gradient_norm_before_clip"] = float(norm)
    trial = lin4_export.export(source, hidden, weight, bias)
    path = output / "candidate.npy"
    if path.exists():
        assert np.array_equal(trial, np.load(path, allow_pickle=False)), "Training replay differs"
    else:
        np.save(path, trial)
    trial = np.load(path, allow_pickle=False)
    restored = Rover(trial.copy()).Control
    assert all(torch.equal(v, hidden.state_dict()[k]) for k, v in restored.lin4.state_dict().items())
    assert torch.equal(restored.output.weight[1], weight) and torch.equal(restored.output.bias[1], bias)
    # Replay the complete exported computation on the same recorded streams.
    with torch.no_grad():
        check_raw, _ = predict(restored.lin4, restored.recurr, restored.activation5,
                               restored.output.weight[1], restored.output.bias[1], batch,
                               sequence, settings["truncation"])
    assert torch.equal(raw, check_raw)
    original.write_csv(output / "training_history.csv", history)
    fit = {**history[-1], "initial": history[0], "trainable_parameters": 1681,
           "candidate_fingerprint": fingerprint(trial), "exported_predictions_match_exactly": True,
           "recorded_inputs_and_labels": True, "sequence_memory": sequence,
           "morph_conditioning_warning": bool(values["changed_recorded_morph_request_signs"])}
    save_json(output / "fit.json", fit)
    return trial, fit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--check-only", action="store_true", help="Prepare, verify and train; no evaluation journeys")
    args = parser.parse_args()
    if args.output and args.resume:
        parser.error("Use --output or --resume")
    start = perf_counter()
    torch.set_num_threads(1)
    torch.manual_seed(44)
    source = np.load(WORKING_BASELINE, allow_pickle=False)
    identity = original.identity(source)
    prior = json.loads((DATA / "summary.json").read_text())
    assert prior["complete"] and identity == prior["source_identity"]
    dataset_hash = hashlib.sha256((DATA / "training_examples.npz").read_bytes()).hexdigest()
    assert dataset_hash == prior["collection"]["dataset_sha256"]
    metadata = json.loads(WORKING_BASELINE.with_suffix(".json").read_text())
    assert hashlib.sha256(WORKING_BASELINE.read_bytes()).hexdigest() == metadata["file_sha256"]
    settings = {"source_identity": identity, "dataset_sha256": dataset_hash,
                "updates": 100, "learning_rate": .0001, "truncation": 16, "gradient_clip": 1.,
                "trainable_parameters": 1681, "methods": list(METHODS),
                "loss": "ordinary raw steering MSE, equal total weight for each of 30 cases",
                "parameter_scope": "lin4 weight and bias plus steering output row; recurrence fixed",
                "sequence": "reset each case; carry updated memory across full recorded case; detach every 16 steps",
                "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    output = args.resume or args.output or PREDICTIVE_RESULTS / ("sequence_steering_"+datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%fZ"))
    if args.resume:
        assert json.loads((output / "settings.json").read_text()) == settings
    else:
        output.mkdir(parents=True, exist_ok=False)
        save_json(output / "settings.json", settings)
        np.save(output / "starting_candidate.npy", source)
    print("Results:", output, flush=True)
    with np.load(DATA / "training_examples.npz", allow_pickle=False) as saved:
        data = {k: saved[k].copy() for k in saved.files}
    baseline_rows = read_scores(ROOT / metadata["scores"])
    baseline_routes = json.loads((ROOT / metadata["routes"]).read_text())
    assert [(r["map"], r["scenario"]) for r in baseline_rows] == [(m+1, s+1) for m in range(6) for s in range(5)]
    hidden = prepare(source, output, data, baseline_rows, baseline_routes)
    batch = padded_cases(hidden, data)
    controller = Rover(source.copy()).Control
    with torch.no_grad():
        _, features = predict(controller.lin4, controller.recurr, controller.activation5,
                              controller.output.weight[1], controller.output.bias[1], batch, False, 16)
        error = float((features[batch["valid"]]-batch["features"][batch["valid"]]).abs().max())
    assert error < 1e-4, "Recorded-memory computation differs from native cached features"
    verification = {"maximum_initial_recorded_feature_error": error,
                    "gradient_path": verify_gradient_path(controller, batch)}
    save_json(output / "verification.json", verification)
    fits, trained = {}, {}
    for method in METHODS:
        folder = output / method
        folder.mkdir(exist_ok=True)
        trained[method], fits[method] = train(source, batch, folder, method, settings)
    if args.check_only:
        print("Preparation, gradient-path and export checks complete; no evaluation journeys. Resume with --resume", output, flush=True)
        return
    comparisons = {"working_0.95": (source, baseline_rows),
                   "original_fitness_winner": (np.load(original.SOURCE / "best_network_candidate.npy", allow_pickle=False), read_scores(original.SOURCE / "network/mask_2/network.csv")),
                   "existing_collection_winner": (np.load(INCUMBENTS / "best_collection_candidate.npy", allow_pickle=False), read_scores(INCUMBENTS / "scale_0.9/network.csv"))}
    cases = [(m, s) for m in range(6) for s in range(5)]
    route_checks = {"working_0.95": verify_routes(baseline_rows, ROOT / metadata["routes"])}
    def run_nn(rover, m, s, record, unused):
        with torch.no_grad():
            return udp.run_single_scenario(rover, m, s, record)
    for method, candidate in trained.items():
        folder = output / method
        print(f"Evaluating saved {method}: all 30 native NN journeys...", flush=True)
        scores = run_checkpointed(candidate, folder, cases, scenario_runner=run_nn, result_prefix="network")
        route_checks[method] = verify_routes(scores, folder / "network_routes.json")
        comparisons[method] = (candidate, scores)
    results, per_case = [], []
    for name, (candidate, scores) in comparisons.items():
        assert [(r["map"]-1, r["scenario"]-1) for r in scores] == cases
        results.append({"method": name, "fitness": float(np.mean([r["fitness"] for r in scores])),
                        "collected": sum(r["collected"] for r in scores), "candidate_fingerprint": fingerprint(candidate),
                        "scores_reused": name not in METHODS, "map6_scenario3_collected": scores[27]["collected"]})
        per_case.extend({"method": name, **r, "difference_from_working": r["fitness"]-a["fitness"]} for a, r in zip(baseline_rows, scores))
    winner = min(results, key=lambda r: r["fitness"])
    collection_winner = max(results, key=lambda r: (r["collected"], -r["fitness"]))
    np.save(output / "best_candidate.npy", comparisons[winner["method"]][0])
    np.save(output / "best_collection_candidate.npy", comparisons[collection_winner["method"]][0])
    original.write_csv(output / "comparison.csv", results)
    original.write_csv(output / "scenario_comparison.csv", per_case)
    summary = {"complete": True, **settings, "fits": fits, "results": results,
               "fitness_winner": winner["method"], "collection_winner": collection_winner["method"],
               "verification": {**verification, "routes": route_checks},
               "examples": len(data["targets"]), "new_evaluation_journeys": 60,
               "minutes_this_invocation": (perf_counter()-start)/60,
               "note": "Matched lin4-plus-output training; only memory treatment differs. TBPTT spans 16 steps while current-network memory values carry through each whole recorded case. Observations and labels stay fixed; gradients do not pass through simulator physics. Full actual evaluations generate their own observations and memory. Known-case comparison, no held-out generalization claim."}
    save_json(output / "summary.json", summary)
    plot(output, results, fits)
    print(json.dumps({k: summary[k] for k in ("results", "fitness_winner", "collection_winner", "minutes_this_invocation")}, indent=2), flush=True)
    if sys.platform == "win32":
        import winsound
        winsound.MessageBeep()


def plot(output, results, fits):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    for method in METHODS:
        import csv
        with (output / method / "training_history.csv").open(newline="") as handle:
            history = list(csv.DictReader(handle))
        axes[0].plot([int(r["update"]) for r in history], [float(r["raw_mse"]) for r in history], marker="o", label=method)
    axes[0].set(title="Recorded-input fitting (different memory treatments)", xlabel="Adam updates", ylabel="Weighted raw-steering MSE")
    axes[0].legend()
    selected = [r for r in results if r["method"] in ("working_0.95", *METHODS)]
    bars = axes[1].bar([r["method"].replace("_", "\n") for r in selected], [r["fitness"] for r in selected])
    for bar, row in zip(bars, selected):
        axes[1].text(bar.get_x()+bar.get_width()/2, bar.get_height(), f"{row['fitness']:.3f}\n{row['collected']}/30", ha="center", va="bottom")
    axes[1].axhline(min(r["fitness"] for r in results), color="green", linestyle="--", label="Best saved NN fitness")
    axes[1].set(title="Actual native-network journeys", ylabel="Fitness (lower is better)", ylim=(0, max(r["fitness"] for r in selected)*1.25))
    axes[1].legend()
    fig.savefig(output / "sequence_steering.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
