"""Collect the student's own journeys, aggregate examples, retrain, and evaluate."""

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _paths import RESULTS, PREDICTIVE_RESULTS
from morphing_udp import Rover, udp
from train_predictive_all_scenarios import collect_examples, scenario_score, train_output

# Next aggregation round: start from the 3.5567 winner and retain its dataset.
EPOCHS = 1000
LEARNING_RATE = 0.001
PREVIOUS_RUN = RESULTS / "kaggle" / "predictive_comparison_20261104_173509_155046Z"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=PREVIOUS_RUN)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--epochs", type=int, default=EPOCHS,
                        help="Additional epochs on the accumulated examples.")
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.learning_rate <= 0:
        parser.error("Epochs and learning rate must be positive.")
    start = perf_counter()
    torch.set_num_threads(1)
    torch.manual_seed(44)

    # 1. Load the retained best student and ALL accumulated examples.
    # Comparison results store the winner as best_candidate.npy at their root.
    source_file = args.input / "best_candidate.npy"
    if not source_file.exists():
        source_file = args.input / "trained_candidate.npy"
    trained_candidate = np.load(source_file, allow_pickle=False)
    immutable_start = trained_candidate.copy()
    with np.load(args.input / "training_examples.npz", allow_pickle=False) as saved:
        # Convert old NumPy arrays to tensors, matching the collector's output.
        old_features = torch.from_numpy(saved["features"]).to(dtype=torch.float32)
        old_targets = torch.from_numpy(saved["targets"]).to(dtype=torch.float32)

    if (old_features.ndim != 2 or old_features.shape[1] != 40
            or old_targets.shape != (len(old_features),) or len(old_targets) == 0):
        raise ValueError("Expected nonempty saved features (N, 40) and targets (N,).")
    if not torch.isfinite(old_features).all() or not torch.isfinite(old_targets).all():
        raise ValueError("Saved examples contain non-finite values.")
    Rover(trained_candidate.copy())  # Confirm the saved design can be reconstructed.
    print("Starting candidate:", source_file, flush=True)
    print("Retained examples:", len(old_targets), flush=True)
    if args.check_only:
        print("Setup OK: winning candidate and accumulated examples load.", flush=True)
        return

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%fZ")
    output = args.output or PREDICTIVE_RESULTS / f"predictive_own_journeys_{run_id}"
    output.mkdir(parents=True, exist_ok=False)
    np.save(output / "starting_candidate.npy", trained_candidate)
    print("Results:", output, flush=True)
    print("Old features:", tuple(old_features.shape), flush=True)
    print("Old targets:", tuple(old_targets.shape), flush=True)

    # 2. The student drives; the teacher's suggestions are only RECORDED.
    print("Collecting examples from the student's own journeys...", flush=True)
    new_features, new_targets, journey_results = collect_examples(trained_candidate.copy())
    print("New features:", tuple(new_features.shape), flush=True)
    print("New targets:", tuple(new_targets.shape), flush=True)
    np.savez_compressed(output / "new_examples.npz",
                        features=new_features.numpy(), targets=new_targets.numpy())

    # 3. Append rows. Join targets in the same order to preserve each pairing.
    # Stored features can be reused because the earlier layers remain fixed.
    features = torch.cat([old_features, new_features], dim=0)
    targets = torch.cat([old_targets, new_targets], dim=0)
    if features.ndim != 2 or features.shape[1] != 40 or targets.shape != (len(features),):
        raise ValueError("Expected features (N, 40) and targets (N,).")
    if not torch.isfinite(features).all() or not torch.isfinite(targets).all():
        raise ValueError("Training examples contain non-finite values.")
    print("Combined features:", tuple(features.shape), flush=True)
    print("Combined targets:", tuple(targets.shape), flush=True)
    np.savez_compressed(output / "training_examples.npz",
                        features=features.numpy(), targets=targets.numpy())

    # 4. Start from the existing student's weights, not the original baseline.
    print(f"Training for {args.epochs} additional epochs on both datasets...", flush=True)
    updated_candidate, before, after = train_output(
        trained_candidate.copy(), features, targets, args.epochs, args.learning_rate
    )
    assert np.array_equal(trained_candidate, immutable_start), "Starting candidate was modified."
    candidate_file = output / "trained_candidate.npy"
    np.save(candidate_file, updated_candidate)
    evaluation_rover = Rover(np.load(candidate_file, allow_pickle=False))

    # 5. Compare fresh journeys with the starting student's recorded journeys.
    # The reused collector calls its fields "baseline_*"; here these refer to
    # the STUDENT passed to collect_examples, not the original ESA baseline.
    rows = []
    print("Evaluating the updated student across all 30 scenarios...", flush=True)
    with (output / "scenario_scores.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = None
        for journey in journey_results:
            with torch.no_grad():
                result = udp.run_single_scenario(
                    evaluation_rover, journey["map"] - 1, journey["scenario"] - 1
                )
            row = {
                "map": journey["map"], "scenario": journey["scenario"],
                "starting_fitness": journey["baseline_fitness"],
                "updated_fitness": scenario_score(result),
                "starting_collected": journey["baseline_collected"],
                "updated_collected": float(result[0]) == 0,
            }
            row["difference"] = row["updated_fitness"] - row["starting_fitness"]
            rows.append(row)
            if writer is None:
                writer = csv.DictWriter(handle, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            handle.flush()
            print(f"Map {row['map']}, Scenario {row['scenario']} | "
                  f"starting {row['starting_fitness']:.6f} | "
                  f"updated {row['updated_fitness']:.6f} | "
                  f"difference {row['difference']:+.6f}", flush=True)

    # 6. Keep the trial for inspection and save the better candidate separately.
    starting_score = float(np.mean([r["starting_fitness"] for r in rows]))
    updated_score = float(np.mean([r["updated_fitness"] for r in rows]))
    improved = updated_score < starting_score
    np.save(output / "best_candidate.npy", updated_candidate if improved else trained_candidate)
    summary = {
        "starting_fitness": starting_score, "updated_fitness": updated_score,
        "best_fitness": min(starting_score, updated_score),
        "decision": "accept updated student" if improved else "keep starting student",
        "starting_collected": sum(r["starting_collected"] for r in rows),
        "updated_collected": sum(r["updated_collected"] for r in rows),
        "scenarios_improved": sum(r["difference"] < 0 for r in rows),
        "scenarios_worsened": sum(r["difference"] > 0 for r in rows),
        "old_examples": len(old_targets), "new_examples": len(new_targets),
        "combined_examples": len(targets), "additional_epochs": args.epochs,
        "learning_rate": args.learning_rate, "previous_run": str(args.input.resolve()),
        "source_candidate": str(source_file.resolve()),
        "before_training": before, "after_training": after,
        "minutes": (perf_counter() - start) / 60,
        "torch_version": str(torch.__version__), "numpy_version": np.__version__,
        "note": "One aggregation round plus additional training. Copying errors use the combined training examples; fitness uses fresh journeys on the same 30 challenge scenarios, not unseen maps.",
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    print("Saved results:", output, flush=True)
    if sys.platform == "win32":
        import winsound
        winsound.MessageBeep()


if __name__ == "__main__":
    main()
