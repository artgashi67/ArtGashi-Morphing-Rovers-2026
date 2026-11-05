"""Compare small mask updates and local terrain-aware steering separately."""

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

SEARCHES = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SEARCHES), str(SEARCHES / "masks"), str(SEARCHES / "predictive")]
from _paths import RESULTS, TEACHER_RESULTS, MASK_RESULTS
from search_mask2_patch_updates import propose_mask2
from terrain_lookahead_teacher import local_mode_view, predicted_step, run_terrain_teacher_scenario
from test_predictive_teacher import run_teacher_scenario, scenario_score
from morphing_udp import MAX_DV, MAX_DA, Rover, Record, SCENARIO_POSITIONS, udp, velocity_function


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def check_setup(candidate):
    rover = Rover(candidate.copy())
    position = SCENARIO_POSITIONS[0][0][:2]
    for angle in [0.0, 0.3, np.pi/2, -1.2]:
        landscape, expected = udp.env.extract_local_view(position, angle, 0)
        observed = local_mode_view(landscape, position.numpy(), position.numpy(), angle)
        # Floating-point interpolation on a smaller crop need not be bit-identical.
        error = float((expected-observed).abs().max())
        assert error < 0.01, error
        for mask in rover.form_masks:
            assert abs(float(velocity_function(mask, expected))-float(velocity_function(mask, observed))) < 0.001
        future = position.numpy()+np.array([12.3, -7.1])
        _, future_expected = udp.env.extract_local_view(torch.tensor(future), angle, 0)
        future_observed = local_mode_view(landscape, position.numpy(), future, angle)
        assert float((future_expected-future_observed).abs().max()) < 0.01
    moved, heading = predicted_step(np.array([0.0, 0.0]), 0.0, 0.5, 1.0)
    assert np.allclose(moved, [MAX_DV*0.5, 0.0]) and heading == MAX_DA
    assert local_mode_view(landscape, position.numpy(), position.numpy()+[100, 0], 0) is None
    print("Setup OK: local terrain matches simulator; movement happens before turning; no unseen terrain used.", flush=True)


def run_arm(candidate, policy, scenarios, output, horizon, reference_teacher="direct"):
    rover, record, rows = Rover(candidate.copy()), Record(), []
    start = perf_counter()
    for map_index, scenario_index in scenarios:
        with torch.no_grad():
            if policy == "route_teacher" or (policy.endswith("teacher") and reference_teacher == "lookahead"):
                result = run_terrain_teacher_scenario(rover, map_index, scenario_index, record, horizon)
            elif policy.endswith("teacher"):
                result = run_teacher_scenario(rover, map_index, scenario_index, record)
            else:
                result = udp.run_single_scenario(rover, map_index, scenario_index, record)
        row = {"map": map_index+1, "scenario": scenario_index+1,
               "fitness": scenario_score(result), "collected": float(result[0]) == 0}
        rows.append(row)
        print(f"{policy} | map {row['map']}, scenario {row['scenario']} | fitness {row['fitness']:.6f} | "
              f"collected {row['collected']}", flush=True)
    write_csv(output / (policy + ".csv"), rows)
    (output / (policy + "_routes.json")).write_text(
        json.dumps(record.data, default=lambda value: value.item()), encoding="utf-8")
    return {"fitness": float(np.mean([row["fitness"] for row in rows])),
            "collected": sum(row["collected"] for row in rows),
            "seconds": perf_counter()-start}, rows, record


def save_plots(output, arm_results, scenarios, reference_teacher="direct"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plots = output / "plots"
    plots.mkdir()
    arms = ["original_teacher", "mask_teacher"]
    if "route_teacher" in arm_results:
        arms.append("route_teacher")
    for map_index in sorted({m for m, s in scenarios}):
        scenario_ids = [s for m, s in scenarios if m == map_index]
        fig, axes = plt.subplots(len(scenario_ids), len(arms), figsize=(4*len(arms), 3.3*len(scenario_ids)), squeeze=False)
        for row, scenario_index in enumerate(scenario_ids):
            for column, name in enumerate(arms):
                summary, scores, recording = arm_results[name]
                ax = axes[row, column]
                udp._plot_trajectory_of_single_scenario(map_index, scenario_index, ax, recording)
                score = next(x for x in scores if x['map']==map_index+1 and x['scenario']==scenario_index+1)
                label = name.replace('_', ' ')
                if reference_teacher == "lookahead":
                    label = "Original masks + lookahead" if name == "original_teacher" else "Updated mask 2 + lookahead"
                ax.set_title(f"{label} | scenario {scenario_index+1}\n"
                             f"{score['fitness']:.3f} | {'collected' if score['collected'] else 'missed'}", fontsize=9)
        fig.suptitle(f"Map {map_index+1}: one change at a time")
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        fig.savefig(plots / f"map_{map_index+1}.png", dpi=120)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, default=RESULTS / "kaggle" /
                        "learning_rate_comparison_20261104_185320_475817Z/best_candidate.npy")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--mask-trials", type=int, default=16)
    parser.add_argument("--amount", type=float, default=0.05)
    parser.add_argument("--reference-teacher", choices=["direct", "lookahead"], default="direct",
                        help="Use lookahead to retest only masks while holding the improved route policy fixed.")
    parser.add_argument("--recording", type=Path,
                        help="Recorded patches to use for mask proposals; defaults to the selected teacher's recording.")
    parser.add_argument("--horizon", type=int, default=4)
    parser.add_argument("--scenario-limit", type=int, default=30)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if not 2 <= args.horizon <= 4 or not 1 <= args.scenario_limit <= 30:
        parser.error("Horizon must be 2 to 4; scenario limit must be 1 to 30.")
    if args.mask_trials < 1 or not 0 < args.amount <= 1:
        parser.error("Mask trials must be positive; amount must be in (0,1].")
    start = perf_counter()
    torch.set_num_threads(1)
    candidate = np.load(args.candidate, allow_pickle=False)
    check_setup(candidate)
    if args.check_only:
        return
    recording_name = ("lookahead_masks_20261105_170833_781606Z" if args.reference_teacher == "lookahead"
                      else "teacher_masks_20261104_223151_305122Z")
    args.recording = args.recording or MASK_RESULTS / recording_name
    if args.reference_teacher == "lookahead":
        recording_summary = json.loads((args.recording / "summary.json").read_text())
        if recording_summary.get("teacher") != "lookahead" or recording_summary.get("lookahead_horizon") != args.horizon:
            raise ValueError("Recording must use the selected lookahead horizon.")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%fZ")
    default_output = (MASK_RESULTS / ("mask2_lookahead_updates_" + run_id)
                      if args.reference_teacher == "lookahead" else TEACHER_RESULTS / ("mask_vs_route_" + run_id))
    output = args.output or default_output
    output.mkdir(parents=True, exist_ok=False)
    print("Results:", output, flush=True)
    np.save(output / "starting_candidate.npy", candidate)
    modified, mask_summary = propose_mask2(candidate, output / "mask_search", args.mask_trials, args.amount, args.recording)
    scenarios = [(m, s) for m, items in enumerate(SCENARIO_POSITIONS) for s in range(len(items))][:args.scenario_limit]
    arm_results = {}
    arms = [("original_teacher", candidate), ("mask_teacher", modified)]
    if args.reference_teacher == "direct":
        arms.append(("route_teacher", candidate))
    arms += [("original_network", candidate), ("mask_network", modified)]
    for name, design in arms:
        arm_results[name] = run_arm(design, name, scenarios, output, args.horizon, args.reference_teacher)
    summary = {
        "candidate": str(args.candidate.resolve()), "scenario_count": len(scenarios),
        "mask_search": mask_summary, "lookahead_horizon": args.horizon,
        "reference_teacher": args.reference_teacher, "recording": str(args.recording.resolve()),
        "arms": {name: values[0] for name, values in arm_results.items()},
        "note": "In lookahead-reference mode, only masks change; the lookahead steering algorithm and settings stay fixed. "
                "Actual paths can change because changed speeds affect planning and later states. "
                "In direct-reference mode, teacher arms change only masks OR steering. "
                "Local planner has no access to terrain outside the current 89x89 view; future morph "
                "requests are held constant during its forecast. Route teacher is NOT an exported NN. "
                "These are the same challenge scenarios, not unseen validation; one setting per method.",
    }
    base_teacher = summary['arms']['original_teacher']['fitness']
    comparisons = [name for name in ['mask_teacher', 'route_teacher'] if name in summary['arms']]
    teacher_improvements = {name: base_teacher-summary['arms'][name]['fitness'] for name in comparisons}
    summary['teacher_fitness_improvements'] = teacher_improvements
    winner = max(teacher_improvements, key=teacher_improvements.get)
    summary['promising_teacher_direction'] = winner if teacher_improvements[winner] > 0 else 'neither in this test'
    keep_mask = summary['arms']['mask_network']['fitness'] < summary['arms']['original_network']['fitness']
    summary['retained_network'] = 'modified mask' if keep_mask else 'original network'
    np.save(output / 'best_network_candidate.npy', modified if keep_mask else candidate)
    if args.reference_teacher == "lookahead":
        keep_teacher_mask = summary['arms']['mask_teacher']['fitness'] < base_teacher
        summary['retained_teacher_masks'] = 'modified mask' if keep_teacher_mask else 'original masks'
        np.save(output / 'best_teacher_candidate.npy', modified if keep_teacher_mask else candidate)
    save_plots(output, arm_results, scenarios, args.reference_teacher)
    summary['minutes'] = (perf_counter()-start)/60
    summary['torch_version'], summary['numpy_version'] = str(torch.__version__), np.__version__
    (output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(summary, indent=2), flush=True)
    if sys.platform == 'win32':
        import winsound
        winsound.MessageBeep()


if __name__ == '__main__':
    main()
