"""Compare baseline steering with direct teacher steering on all 30 scenarios.

This is a diagnostic: the teacher reads simulator position and current speed.
Its commands are not encoded in an exported network candidate.
"""

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

SEARCHES = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SEARCHES))
from _paths import BASELINES, TEACHER_RESULTS as RESULTS
sys.path.insert(0, str(SEARCHES / "predictive"))
from train_predictive_all_scenarios import predictive_steering, scenario_score
from morphing_udp import Record, Rover, SCENARIO_POSITIONS, udp


def run_teacher_scenario(rover, map_index, scenario_index, recording=None):
    target_position = SCENARIO_POSITIONS[map_index][scenario_index][2:4]

    def replace_steering(controller, inputs, output):
        mode_command, steering_command, memory = output
        _, mode_view = udp.env.extract_local_view(
            rover.position, rover.angle, map_index
        )
        velocity_factor = rover.velocity_calculation(mode_view)
        distance_vector = target_position - rover.position
        command = predictive_steering(
            distance_vector.detach().cpu().numpy(),
            float(rover.angle), float(velocity_factor),
        )
        # Keep the network's mode request and updated memory, replacing only
        # the steering value that update_rover_state will actually use.
        return mode_command, torch.full_like(steering_command, command), memory

    hook = rover.Control.register_forward_hook(replace_steering)
    try:
        with torch.no_grad():
            return udp.run_single_scenario(rover, map_index, scenario_index, recording)
    finally:
        hook.remove()


def save_route_plots(output, baseline_record, teacher_record, rows):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plots = output / "plots"
    plots.mkdir(exist_ok=True)
    rows_by_scenario = {(r["map"] - 1, r["scenario"] - 1): r for r in rows}
    legend = [
        Line2D([], [], color="black", label="Route"),
        Line2D([], [], color="blue", marker="o", linestyle="", label="Start"),
        Line2D([], [], color="darkorange", marker="o", linestyle="", label="Final position"),
        Line2D([], [], color="red", marker="D", linestyle="", label="Sample target"),
    ]

    # Five journeys per map, with baseline and teacher side by side.
    for map_index in range(len(SCENARIO_POSITIONS)):
        scenarios = len(SCENARIO_POSITIONS[map_index])
        fig, axes = plt.subplots(scenarios, 2, figsize=(9, 3.3 * scenarios), squeeze=False)
        for scenario_index in range(scenarios):
            row = rows_by_scenario[map_index, scenario_index]
            for column, (name, recording, prefix) in enumerate([
                ("Baseline", baseline_record, "baseline"),
                ("Predictive teacher", teacher_record, "teacher"),
            ]):
                ax = axes[scenario_index, column]
                udp._plot_trajectory_of_single_scenario(
                    map_index, scenario_index, ax, recording
                )
                status = "collected" if row[f"{prefix}_collected"] else "missed"
                ax.set_title(f"Scenario {scenario_index + 1}: {name}\n"
                             f"fitness {row[f'{prefix}_fitness']:.3f} | {status}", fontsize=10)
        fig.suptitle(f"Map {map_index + 1}: baseline vs predictive steering", fontsize=15)
        fig.legend(handles=legend, loc="lower center", ncol=4)
        fig.tight_layout(rect=(0, 0.025, 1, 0.965))
        fig.savefig(plots / f"map_{map_index + 1}_comparison.png", dpi=140)
        plt.close(fig)

    # One overview showing the teacher's routes across all 30 scenarios.
    fig, axes = plt.subplots(len(SCENARIO_POSITIONS), len(SCENARIO_POSITIONS[0]),
                             figsize=(16, 18), squeeze=False)
    for map_index, scenarios in enumerate(SCENARIO_POSITIONS):
        for scenario_index in range(len(scenarios)):
            ax = axes[map_index, scenario_index]
            udp._plot_trajectory_of_single_scenario(
                map_index, scenario_index, ax, teacher_record
            )
            row = rows_by_scenario[map_index, scenario_index]
            status = "collected" if row["teacher_collected"] else "MISSED"
            ax.set_title(f"Map {map_index + 1}, Scenario {scenario_index + 1}\n"
                         f"{row['teacher_fitness']:.3f} | {status}", fontsize=9)
    fig.suptitle("Direct predictive steering: all 30 journeys", fontsize=17)
    fig.legend(handles=legend, loc="lower center", ncol=4)
    fig.tight_layout(rect=(0, 0.025, 1, 0.97))
    fig.savefig(plots / "teacher_all_scenarios.png", dpi=140)
    plt.close(fig)
    print("Route plots saved to:", plots, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plots-only", type=Path,
                        help="Rebuild plots from an existing result folder with trajectories.json.")
    args = parser.parse_args()
    import matplotlib.pyplot as plt
    plt.switch_backend("Agg")  # Save figures without opening or blocking on windows.
    if args.plots_only is not None:
        saved = json.loads((args.plots_only / "trajectories.json").read_text(encoding="utf-8"))
        save_route_plots(args.plots_only, saved["baseline"], saved["teacher"], saved["rows"])
        return
    start = perf_counter()
    torch.set_num_threads(1)
    baseline = np.load(BASELINES / "baseline_6_649377.npy", allow_pickle=False)
    baseline_rover = Rover(baseline)
    teacher_rover = Rover(baseline)
    baseline_record = Record()
    teacher_record = Record()
    output = RESULTS / ("predictive_teacher_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    print("Lower fitness is better. Comparing the same baseline in this environment.", flush=True)
    print("Results:", output, flush=True)

    with (output / "scenario_scores.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = None
        for map_index in range(len(SCENARIO_POSITIONS)):
            for scenario_index in range(len(SCENARIO_POSITIONS[map_index])):
                with torch.no_grad():
                    baseline_result = udp.run_single_scenario(
                        baseline_rover, map_index, scenario_index, baseline_record
                    )
                teacher_result = run_teacher_scenario(
                    teacher_rover, map_index, scenario_index, teacher_record
                )
                baseline_score = scenario_score(baseline_result)
                teacher_score = scenario_score(teacher_result)
                row = {
                    "map": map_index + 1, "scenario": scenario_index + 1,
                    "baseline_fitness": baseline_score, "teacher_fitness": teacher_score,
                    "difference": teacher_score - baseline_score,
                    "baseline_collected": float(baseline_result[0]) == 0,
                    "teacher_collected": float(teacher_result[0]) == 0,
                }
                rows.append(row)
                if writer is None:
                    writer = csv.DictWriter(handle, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                handle.flush()
                print(f"Map {map_index + 1}, Scenario {scenario_index + 1} | "
                      f"baseline {baseline_score:.6f} | teacher {teacher_score:.6f} | "
                      f"collected {row['baseline_collected']}/{row['teacher_collected']}", flush=True)

    # Store the routes so plots can be recreated without rerunning simulations.
    (output / "trajectories.json").write_text(json.dumps({
        "baseline": baseline_record.data, "teacher": teacher_record.data, "rows": rows,
    # Record can contain NumPy mode IDs; convert these scalars to Python numbers.
    }, default=lambda value: value.item()), encoding="utf-8")
    save_route_plots(output, baseline_record, teacher_record, rows)

    summary = {
        "baseline_fitness": float(np.mean([r["baseline_fitness"] for r in rows])),
        "teacher_fitness": float(np.mean([r["teacher_fitness"] for r in rows])),
        "baseline_collected": sum(r["baseline_collected"] for r in rows),
        "teacher_collected": sum(r["teacher_collected"] for r in rows),
        "scenarios_improved": sum(r["difference"] < 0 for r in rows),
        "scenarios_worsened": sum(r["difference"] > 0 for r in rows),
        "scenarios_unchanged": sum(r["difference"] == 0 for r in rows),
        "minutes": (perf_counter() - start) / 60,
        "torch_version": str(torch.__version__), "numpy_version": np.__version__,
        "note": "Direct teacher diagnostic, not a trained network or exported challenge candidate.",
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    if sys.platform == "win32":
        import winsound
        winsound.MessageBeep()


if __name__ == "__main__":
    main()
