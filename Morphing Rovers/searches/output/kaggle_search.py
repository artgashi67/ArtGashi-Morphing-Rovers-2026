"""Ten independent output-layer hill climbs, with resumable checkpoints."""

import sys
from pathlib import Path

# Locate the shared path helper when running this file directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import csv
import hashlib
import json
import os
from _paths import ROOT, BASELINES, RESULTS
from time import perf_counter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--first-seed", type=int, default=44)
    parser.add_argument("--step-size", type=float, default=0.01)
    default_output = (
        Path("/kaggle/working/rover_results")
        if Path("/kaggle/working").is_dir()
        else RESULTS / "kaggle"
    )
    parser.add_argument("--output", type=Path, default=default_output)
    args = parser.parse_args()
    if args.runs < 1 or args.trials < 1 or args.step_size <= 0:
        parser.error("runs, trials, and step-size must be positive")

    import numpy as np
    import torch
    from morphing_udp import udp, Rover

    project = ROOT
    baseline_path = BASELINES / "baseline_6_649377.npy"
    baseline = np.load(baseline_path, allow_pickle=False)
    lower, upper = udp.get_bounds()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    # Reject checkpoints made with different inputs or experiment settings.
    config = {
        "algorithm": "output_layer_random_hill_climbing",
        "step_size": args.step_size,
        "baseline_sha256": hashlib.sha256(baseline_path.read_bytes()).hexdigest(),
        "simulator_sha256": hashlib.sha256(
            (project / "morphing_udp.py").read_bytes()
        ).hexdigest(),
        "numpy_version": np.__version__,
        "torch_version": torch.__version__,
    }
    config_text = json.dumps(config, sort_keys=True)
    metadata_path = output / "experiment.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text())
        if metadata["config"] != config:
            raise ValueError("Experiment settings changed. Use a new --output folder.")
        baseline_score = metadata["baseline_score"]
    else:
        print("Evaluating the fixed baseline once...", flush=True)
        baseline_score = udp.fitness(baseline)[0]
        metadata_path.write_text(json.dumps({
            "config": config,
            "baseline_score": baseline_score,
        }, indent=2))
    print("Baseline fitness:", baseline_score, flush=True)

    summaries = []
    for seed in range(args.first_seed, args.first_seed + args.runs):
        checkpoint = output / f"seed_{seed}.npz"
        rng = np.random.default_rng(seed)
        best_candidate = baseline.copy()
        best_score = baseline_score
        history = []

        if checkpoint.exists():
            with np.load(checkpoint, allow_pickle=False) as saved:
                if saved["config"].item() != config_text:
                    raise ValueError(f"Incompatible checkpoint: {checkpoint}")
                best_candidate = saved["candidate"].copy()
                best_score = float(saved["score"].item())
                history = json.loads(saved["history"].item())
                rng.bit_generator.state = json.loads(saved["rng_state"].item())

        print(f"\nSeed {seed}: {len(history)} trials already completed", flush=True)
        for trial in range(len(history), args.trials):
            start = perf_counter()
            rover = Rover(best_candidate)
            for parameter in (rover.Control.output.weight, rover.Control.output.bias):
                changes = rng.normal(0.0, args.step_size, size=parameter.shape)
                parameter += torch.tensor(changes, dtype=parameter.dtype)

            # Keep the proposed candidate inside the challenge's bounds.
            candidate = np.clip(np.asarray(rover.chromosome), lower, upper)
            score = udp.fitness(candidate)[0]
            accepted = score < best_score
            if accepted:
                best_candidate = candidate.copy()
                best_score = score

            history.append({
                "seed": seed, "trial": trial + 1, "trial_score": score,
                "best_score": best_score, "accepted": accepted,
                "seconds": perf_counter() - start,
            })

            # One atomic checkpoint keeps the candidate, score, history, and
            # generator state together. An interrupted trial can be repeated.
            temporary = checkpoint.with_suffix(".tmp")
            with temporary.open("wb") as stream:
                np.savez_compressed(
                    stream, candidate=best_candidate, score=best_score,
                    history=json.dumps(history),
                    rng_state=json.dumps(rng.bit_generator.state),
                    config=config_text,
                )
            os.replace(temporary, checkpoint)
            print(
                f"Seed {seed} | trial {trial + 1}/{args.trials} | "
                f"score {score:.6f} | best {best_score:.6f} | "
                f"{'accepted' if accepted else 'rejected'}",
                flush=True,
            )

        # Convenient exports; the .npz remains the authoritative checkpoint.
        np.save(output / f"best_output_seed_{seed}.npy", best_candidate)
        if history:
            with (output / f"trials_seed_{seed}.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(history[0]))
                writer.writeheader()
                writer.writerows(history)
        summaries.append({
            "seed": seed, "completed_trials": len(history),
            "baseline_score": baseline_score, "best_score": best_score,
            "accepted_trials": sum(row["accepted"] for row in history),
        })
        with (output / "summary.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
            writer.writeheader()
            writer.writerows(summaries)

    scores = [row["best_score"] for row in summaries]
    winner = min(summaries, key=lambda row: row["best_score"])
    print("\nFinished. Best run:", winner, flush=True)
    print("Mean final fitness:", float(np.mean(scores)), flush=True)
    print("Median final fitness:", float(np.median(scores)), flush=True)
    print("Results saved in:", output, flush=True)


if __name__ == "__main__":
    main()
