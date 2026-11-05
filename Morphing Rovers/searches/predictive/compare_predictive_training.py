"""Compare two training methods from the same saved student and example set."""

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
from train_predictive_all_scenarios import (
    collect_examples, command_metrics, scenario_score, train_output,
)


def load_checkpoint(folder):
    # Prefer the retained best candidate when a previous trial was rejected.
    candidate_file = folder / "best_candidate.npy"
    if not candidate_file.exists():
        candidate_file = folder / "trained_candidate.npy"
    candidate = np.load(candidate_file, allow_pickle=False)
    with np.load(folder / "training_examples.npz", allow_pickle=False) as saved:
        features = torch.from_numpy(saved["features"].copy()).float()
        targets = torch.from_numpy(saved["targets"].copy()).float()
    if features.ndim != 2 or features.shape[1] != 40 or targets.shape != (len(features),):
        raise ValueError("Expected saved features (N, 40) and targets (N,).")
    if len(targets) == 0 or not torch.isfinite(features).all() or not torch.isfinite(targets).all():
        raise ValueError("Examples must be nonempty and finite.")
    Rover(candidate.copy())  # Check that the chromosome can construct a rover.
    return candidate, features, targets, candidate_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=(
        RESULTS / "kaggle" / "predictive_all_20261104_163141_181959"
    ))
    parser.add_argument("--output", type=Path, default=PREDICTIVE_RESULTS / "predictive_training_comparison")
    parser.add_argument("--epochs", type=int, default=1000,
                        help="Additional full-batch optimizer steps for EACH method.")
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.learning_rate <= 0:
        parser.error("Epochs and learning rate must be positive.")
    torch.set_num_threads(1)
    torch.manual_seed(44)
    start = perf_counter()

    starting, old_features, old_targets, source = load_checkpoint(args.input)
    print("Starting candidate:", source, flush=True)
    print("Saved examples:", tuple(old_features.shape), flush=True)
    if args.check_only:
        print("Setup OK: checkpoint and examples load; both methods start from independent copies.", flush=True)
        return

    args.output.mkdir(parents=True, exist_ok=False)
    np.save(args.output / "starting_candidate.npy", starting)
    immutable_start = starting.copy()

    # Collect ONCE from the starting student. These journeys also give us the
    # common starting score in the environment used for this comparison.
    print("Collecting the starting student's journeys and teacher labels...", flush=True)
    new_features, new_targets, journeys = collect_examples(starting.copy())
    np.savez_compressed(args.output / "new_examples.npz",
                        features=new_features.numpy(), targets=new_targets.numpy())
    datasets = {
        "longer_training": (old_features, old_targets),
        "own_journeys": (
            torch.cat([old_features, new_features], dim=0),
            torch.cat([old_targets, new_targets], dim=0),
        ),
    }
    starting_score = float(np.mean([j["baseline_fitness"] for j in journeys]))
    starting_collected = sum(j["baseline_collected"] for j in journeys)
    report = {
        "starting_fitness": starting_score, "starting_collected": starting_collected,
        "scenario_count": len(journeys), "source_candidate": str(source.resolve()),
        "old_examples": len(old_targets), "new_examples": len(new_targets),
        "additional_epochs_per_method": args.epochs, "learning_rate": args.learning_rate,
        "methods": {},
        "note": "Same starting weights, CPU settings, learning rate and additional optimizer-step count. Each method uses a fresh Adam optimizer. Method B has more examples per step; this is not an equal-data or equal-runtime comparison.",
        "torch_version": str(torch.__version__), "numpy_version": np.__version__,
    }
    candidates = {}
    all_rows = {
        (j["map"], j["scenario"]): {
            "map": j["map"], "scenario": j["scenario"],
            "starting_fitness": j["baseline_fitness"],
            "starting_collected": j["baseline_collected"],
        } for j in journeys
    }

    # Run the methods sequentially in one unattended job. Method B does NOT
    # inherit Method A's newly trained weights.
    for name, (features, targets) in datasets.items():
        branch = args.output / name
        branch.mkdir()
        print(f"\n{name}: {len(targets)} examples, {args.epochs} additional epochs", flush=True)
        np.savez_compressed(branch / "training_examples.npz",
                            features=features.numpy(), targets=targets.numpy())
        trained, before, after = train_output(
            starting.copy(), features, targets, args.epochs, args.learning_rate
        )
        assert np.array_equal(starting, immutable_start), "Starting candidate was modified."
        np.save(branch / "trained_candidate.npy", trained)
        # Rebuild the saved candidate for fresh-journey evaluation.
        rover = Rover(np.load(branch / "trained_candidate.npy", allow_pickle=False))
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
                all_rows[row["map"], row["scenario"]].update({
                    name + "_fitness": row["trained_fitness"],
                    name + "_collected": row["trained_collected"],
                })
                print(f"{name} | Map {row['map']}, Scenario {row['scenario']} | "
                      f"fitness {row['trained_fitness']:.6f} | "
                      f"difference {row['difference']:+.6f}", flush=True)
        score = float(np.mean([r["trained_fitness"] for r in rows]))
        method = {
            "fitness": score, "samples_collected": sum(r["trained_collected"] for r in rows),
            "scenarios_improved": sum(r["difference"] < 0 for r in rows),
            "scenarios_worsened": sum(r["difference"] > 0 for r in rows),
            "training_examples": len(targets), "before_training": before, "after_training": after,
            # Report copying on COMMON sets too; each branch's own loss uses
            # a different dataset and is not directly comparable across methods.
            "copying_on_old_examples": command_metrics(rover.Control, old_features, old_targets),
            "copying_on_student_examples": command_metrics(rover.Control, new_features, new_targets),
        }
        report["methods"][name] = method
        candidates[name] = trained
        np.save(branch / "best_candidate.npy", trained if score < starting_score else starting)
        (branch / "summary.json").write_text(json.dumps(method, indent=2), encoding="utf-8")
        (args.output / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    scores = {"starting_student": starting_score}
    scores.update({name: result["fitness"] for name, result in report["methods"].items()})
    winner = min(scores, key=scores.get)
    report["winner"] = winner
    report["best_fitness"] = scores[winner]
    report["minutes"] = (perf_counter() - start) / 60
    best = starting if winner == "starting_student" else candidates[winner]
    best_features, best_targets = (
        (old_features, old_targets) if winner == "starting_student" else datasets[winner]
    )
    np.save(args.output / "best_candidate.npy", best)
    # The root folder is a reusable winning checkpoint, including its dataset.
    np.savez_compressed(args.output / "training_examples.npz",
                        features=best_features.numpy(), targets=best_targets.numpy())
    with (args.output / "comparison.csv").open("w", newline="", encoding="utf-8") as handle:
        rows = list(all_rows.values())
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    print("Results:", args.output.resolve(), flush=True)


if __name__ == "__main__":
    main()
