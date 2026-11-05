"""Collect baseline journeys, fit steering, then evaluate fresh journeys.

Only the output layer's steering row is trained. The simulator is unchanged.
This measures performance on the challenge scenarios, not unseen maps.
"""

import argparse
import csv
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _paths import BASELINES, RESULTS, PREDICTIVE_RESULTS
from morphing_udp import MAX_DA, MAX_DV, Rover, SCENARIO_POSITIONS, minimal_angle_diff, udp


def predictive_steering(distance_vector, heading, velocity_factor):
    direction = np.array([np.cos(heading), np.sin(heading)])
    displacement = MAX_DV * float(velocity_factor) * direction
    remaining_vector = np.asarray(distance_vector) - displacement
    target_angle = np.arctan2(remaining_vector[1], remaining_vector[0])
    error = minimal_angle_diff(target_angle, heading)
    return float(np.clip(error / MAX_DA, -1.0, 1.0))


def scenario_score(result):
    return float((1 + result[0]) * result[1])


def collect_examples(baseline):
    rover = Rover(baseline)
    features, targets, baseline_rows = [], [], []

    for map_index in range(len(SCENARIO_POSITIONS)):
        for scenario_index in range(len(SCENARIO_POSITIONS[map_index])):
            # Each scenario has a different target. Set it BEFORE its journey.
            target_position = SCENARIO_POSITIONS[map_index][scenario_index][2:4]
            count_before = len(targets)

            def observe_output(layer, inputs):
                # This hook runs just before output(xlat). inputs[0] is xlat:
                # the 40 features we previously extracted with a batched forward.
                features.append(inputs[0].detach().reshape(-1).clone())
                _, mode_view = udp.env.extract_local_view(
                    rover.position, rover.angle, map_index
                )
                velocity_factor = rover.velocity_calculation(mode_view)
                distance_vector = target_position - rover.position
                targets.append(predictive_steering(
                    distance_vector.detach().cpu().numpy(),
                    float(rover.angle), float(velocity_factor),
                ))

            hook = rover.Control.output.register_forward_pre_hook(observe_output)
            try:
                with torch.no_grad():
                    result = udp.run_single_scenario(rover, map_index, scenario_index)
            finally:
                hook.remove()

            row = {
                "map": map_index + 1,
                "scenario": scenario_index + 1,
                "examples": len(targets) - count_before,
                "baseline_fitness": scenario_score(result),
                "baseline_collected": float(result[0]) == 0,
            }
            baseline_rows.append(row)
            print(f"Collected Map {row['map']}, Scenario {row['scenario']}: "
                  f"{row['examples']} examples | fitness {row['baseline_fitness']:.6f}",
                  flush=True)

    return (torch.stack(features),
            torch.tensor(targets, dtype=torch.float32), baseline_rows)


def command_metrics(controller, features, targets):
    with torch.no_grad():
        commands = controller.output(features)[:, 1].clamp(-1, 1)
        errors = commands - targets
        return {"command_mse": float(errors.square().mean()),
                "command_mae": float(errors.abs().mean()),
                "turn_mae_degrees": float(errors.abs().mean()) * MAX_DA * 180 / np.pi}


def train_output(baseline, features, targets, epochs, learning_rate):
    student = Rover(baseline).Control
    student.output.weight.requires_grad_(True)
    student.output.bias.requires_grad_(True)
    optimizer = torch.optim.Adam(student.output.parameters(), lr=learning_rate)
    before = command_metrics(student, features, targets)
    print("Before training:", before, flush=True)

    for epoch in range(epochs):
        raw_steering = student.output(features)[:, 1]
        loss = (raw_steering - targets).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            student.output.weight[1].clamp_(-100, 100)
            student.output.bias[1].clamp_(-100, 100)
        if (epoch + 1) % 20 == 0 or epoch + 1 == epochs:
            print(f"Epoch {epoch + 1}/{epochs} | raw steering MSE {loss.item():.9f}",
                  flush=True)

    after = command_metrics(student, features, targets)
    print("After training:", after, flush=True)
    trained_rover = Rover(baseline)
    trained_rover.Control = student
    return np.asarray(trained_rover.chromosome), before, after


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--output", type=Path, default=PREDICTIVE_RESULTS / "predictive_all_scenarios")
    args = parser.parse_args()
    if args.epochs < 1 or args.learning_rate <= 0 or args.threads < 1:
        parser.error("Epochs, learning rate, and threads must be positive.")
    # Small convolutions often benefit from avoiding CPU threading overhead.
    torch.set_num_threads(args.threads)
    torch.manual_seed(44)
    start = perf_counter()
    args.output.mkdir(parents=True, exist_ok=False)
    baseline = np.load(BASELINES / "baseline_6_649377.npy", allow_pickle=False)

    print("1. Collecting examples and baseline scores across all 30 scenarios...", flush=True)
    features, targets, rows = collect_examples(baseline)
    np.savez_compressed(args.output / "training_examples.npz",
                        features=features.numpy(), targets=targets.numpy())
    print("Feature batch:", tuple(features.shape), "Targets:", tuple(targets.shape), flush=True)

    print("2. Training the steering output row...", flush=True)
    trained_candidate, before, after = train_output(
        baseline, features, targets, args.epochs, args.learning_rate
    )
    candidate_file = args.output / "trained_candidate.npy"
    np.save(candidate_file, trained_candidate)
    # Evaluate the file we actually saved, rather than the in-memory student.
    evaluation_rover = Rover(np.load(candidate_file, allow_pickle=False))

    print("3. Evaluating fresh journeys with the exported trained candidate...", flush=True)
    csv_file = args.output / "scenario_scores.csv"
    with csv_file.open("w", newline="", encoding="utf-8") as handle:
        writer = None
        for row in rows:
            with torch.no_grad():
                result = udp.run_single_scenario(
                    evaluation_rover, row["map"] - 1, row["scenario"] - 1
                )
            row["trained_fitness"] = scenario_score(result)
            row["trained_collected"] = float(result[0]) == 0
            row["difference"] = row["trained_fitness"] - row["baseline_fitness"]
            if writer is None:
                writer = csv.DictWriter(handle, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            handle.flush()
            print(f"Map {row['map']}, Scenario {row['scenario']} | "
                  f"baseline {row['baseline_fitness']:.6f} | "
                  f"trained {row['trained_fitness']:.6f} | "
                  f"difference {row['difference']:+.6f}", flush=True)

    baseline_score = float(np.mean([r["baseline_fitness"] for r in rows]))
    trained_score = float(np.mean([r["trained_fitness"] for r in rows]))
    improved = trained_score < baseline_score
    # Keep the trained trial for analysis even when it fails to improve fitness.
    np.save(args.output / "best_candidate.npy", trained_candidate if improved else baseline)
    summary = {
        "baseline_fitness": baseline_score, "trained_fitness": trained_score,
        "decision": "accept trained candidate" if improved else "keep baseline",
        "baseline_collected": sum(r["baseline_collected"] for r in rows),
        "trained_collected": sum(r["trained_collected"] for r in rows),
        "examples": len(targets), "epochs": args.epochs,
        "learning_rate": args.learning_rate, "threads": args.threads,
        "before_training": before, "after_training": after,
        "minutes": (perf_counter() - start) / 60,
        "note": "Imitation errors are measured on training examples; fitness uses fresh journeys on the same 30 challenge scenarios.",
        "torch_version": str(torch.__version__), "numpy_version": np.__version__,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    print("Results saved to:", args.output.resolve(), flush=True)
    if sys.platform == "win32":
        import winsound
        winsound.MessageBeep()


if __name__ == "__main__":
    main()
