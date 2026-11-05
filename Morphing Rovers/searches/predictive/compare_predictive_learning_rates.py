"""Compare learning rates on one shared own-journey dataset and starting student."""

import argparse
import csv
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _paths import RESULTS, PREDICTIVE_RESULTS
from morphing_udp import Rover, udp
from compare_predictive_training import load_checkpoint
from train_predictive_all_scenarios import (
    collect_examples, command_metrics, scenario_score, train_output,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=(
        RESULTS / "kaggle" / "predictive_comparison_20261104_173509_155046Z"
    ))
    parser.add_argument("--output", type=Path, default=PREDICTIVE_RESULTS / "learning_rate_comparison")
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--learning-rates", type=float, nargs="+",
                        default=[0.0001, 0.0003, 0.003])
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or any(not np.isfinite(rate) or rate <= 0 for rate in args.learning_rates):
        parser.error("Epochs and learning rates must be positive and finite.")
    if len(set(args.learning_rates)) != len(args.learning_rates):
        parser.error("Each learning rate must be unique.")
    torch.set_num_threads(1)
    torch.manual_seed(44)
    start = perf_counter()

    starting, old_features, old_targets, source = load_checkpoint(args.input)
    immutable_start = starting.copy()
    print("Starting candidate:", source, flush=True)
    print("Retained examples:", len(old_targets), flush=True)
    print("Learning rates:", args.learning_rates, flush=True)
    if args.check_only:
        print("Setup OK: checkpoint and examples load; rates use independent copies.", flush=True)
        return

    args.output.mkdir(parents=True, exist_ok=False)
    np.save(args.output / "starting_candidate.npy", starting)
    print("Collecting ONE shared set of teacher-labeled student journeys...", flush=True)
    new_features, new_targets, journeys = collect_examples(starting.copy())
    features = torch.cat([old_features, new_features], dim=0)
    targets = torch.cat([old_targets, new_targets], dim=0)
    if features.shape != (len(targets), 40):
        raise ValueError("Expected combined features (N, 40) and targets (N,).")
    if not torch.isfinite(features).all() or not torch.isfinite(targets).all():
        raise ValueError("Examples contain non-finite values.")
    np.savez_compressed(args.output / "new_examples.npz",
                        features=new_features.numpy(), targets=new_targets.numpy())
    np.savez_compressed(args.output / "training_examples.npz",
                        features=features.numpy(), targets=targets.numpy())
    starting_score = float(np.mean([j["baseline_fitness"] for j in journeys]))
    starting_collected = sum(j["baseline_collected"] for j in journeys)
    report = {
        "starting_fitness": starting_score, "starting_collected": starting_collected,
        "scenario_count": len(journeys), "source_candidate": str(source.resolve()),
        "old_examples": len(old_targets), "new_examples": len(new_targets),
        "combined_examples": len(targets), "additional_epochs_per_rate": args.epochs,
        "learning_rates": args.learning_rates, "trials": {},
        "torch_version": str(torch.__version__), "numpy_version": np.__version__,
        "note": "All rates start from independent copies of the same weights and train on the exact same combined examples for the same number of additional full-batch updates. Each uses a fresh Adam optimizer. The separate 0.001 Round 2 job may have regenerated different examples, so it is a reference rather than an identical-data control.",
    }
    comparison = {
        (j["map"], j["scenario"]): {
            "map": j["map"], "scenario": j["scenario"],
            "starting_fitness": j["baseline_fitness"],
            "starting_collected": j["baseline_collected"],
        } for j in journeys
    }
    candidates = {}
    summary_rows = []

    for rate in args.learning_rates:
        name = ("lr_" + str(rate)).replace(".", "_")
        branch = args.output / name
        branch.mkdir()
        print(f"\n{name}: {args.epochs} additional epochs, {len(targets)} shared examples", flush=True)
        candidate, before, after = train_output(
            starting.copy(), features, targets, args.epochs, rate
        )
        assert np.array_equal(starting, immutable_start), "Starting weights were modified."
        candidate_file = branch / "trained_candidate.npy"
        np.save(candidate_file, candidate)
        rover = Rover(np.load(candidate_file, allow_pickle=False))
        rows = []
        with (branch / "scenario_scores.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = None
            for journey in journeys:
                with torch.no_grad():
                    result = udp.run_single_scenario(
                        rover, journey["map"] - 1, journey["scenario"] - 1
                    )
                row = {
                    "map": journey["map"], "scenario": journey["scenario"],
                    "starting_fitness": journey["baseline_fitness"],
                    "trained_fitness": scenario_score(result),
                    "starting_collected": journey["baseline_collected"],
                    "trained_collected": float(result[0]) == 0,
                }
                row["difference"] = row["trained_fitness"] - row["starting_fitness"]
                rows.append(row)
                if writer is None:
                    writer = csv.DictWriter(handle, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                handle.flush()
                comparison[row["map"], row["scenario"]].update({
                    name + "_fitness": row["trained_fitness"],
                    name + "_collected": row["trained_collected"],
                })
                print(f"{name} | Map {row['map']}, Scenario {row['scenario']} | "
                      f"fitness {row['trained_fitness']:.6f} | "
                      f"difference {row['difference']:+.6f}", flush=True)
        fitness = float(np.mean([r["trained_fitness"] for r in rows]))
        trial = {
            "learning_rate": rate, "fitness": fitness,
            "samples_collected": sum(r["trained_collected"] for r in rows),
            "scenarios_improved": sum(r["difference"] < 0 for r in rows),
            "scenarios_worsened": sum(r["difference"] > 0 for r in rows),
            "before_training": before, "after_training": after,
            "copying_on_old_examples": command_metrics(rover.Control, old_features, old_targets),
            "copying_on_new_examples": command_metrics(rover.Control, new_features, new_targets),
        }
        report["trials"][name] = trial
        candidates[name] = candidate
        np.save(branch / "best_candidate.npy", candidate if fitness < starting_score else starting)
        (branch / "summary.json").write_text(json.dumps(trial, indent=2), encoding="utf-8")
        (args.output / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        summary_rows.append({
            "learning_rate": rate, "fitness": fitness,
            "samples_collected": trial["samples_collected"],
            "difference": fitness - starting_score,
            "command_mse": after["command_mse"],
        })

    scores = {"starting_student": starting_score}
    scores.update({name: trial["fitness"] for name, trial in report["trials"].items()})
    winner = min(scores, key=scores.get)
    report["winner"] = winner
    report["best_fitness"] = scores[winner]
    report["minutes"] = (perf_counter() - start) / 60
    np.save(args.output / "best_candidate.npy",
            starting if winner == "starting_student" else candidates[winner])
    for filename, rows in [
        ("comparison.csv", list(comparison.values())),
        ("learning_rates.csv", summary_rows),
    ]:
        with (args.output / filename).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (args.output / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    print("Results:", args.output.resolve(), flush=True)


if __name__ == "__main__":
    main()
