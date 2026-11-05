"""Compare the four-step teacher with a larger-view waypoint teacher."""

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
sys.path[:0] = [str(SEARCHES), str(SEARCHES / "predictive")]
from _paths import MASK_RESULTS, TEACHER_RESULTS
from waypoint_teacher import LocalWaypointTeacher, run_waypoint_scenario
from terrain_lookahead_teacher import run_terrain_teacher_scenario
from train_predictive_all_scenarios import scenario_score
from morphing_udp import Record, Rover, SCENARIO_POSITIONS, udp

REFERENCE = MASK_RESULTS / "mask2_lookahead_updates_20261105_171752_582126Z"


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def check_setup(candidate):
    rover = Rover(candidate.copy())
    rover.reset(SCENARIO_POSITIONS[0][0][:2].clone())
    landscape, _ = udp.env.extract_local_view(rover.position, rover.angle, 0)
    position, memory = rover.position.clone(), rover.latent_state.clone()
    teacher = LocalWaypointTeacher()
    target = SCENARIO_POSITIONS[0][0][2:4].cpu().numpy()
    with torch.no_grad():
        command = teacher.command(rover, landscape, target, 0, True)
    assert np.isfinite(command) and -1 <= command <= 1
    assert teacher.route is not None and np.isfinite(teacher.route).all()
    assert np.max(np.abs(teacher.route-position.numpy())) <= 32.001
    assert torch.equal(rover.position, position) and torch.equal(rover.latent_state, memory)
    assert rover.angle == 0 and rover.current_mode == 0 and rover.cooldown == 0
    print("Setup OK: finite bounded turn, route within current view, no mutation of the real rover.", flush=True)


def cached_reference(candidate, scenarios):
    summary = json.loads((REFERENCE / "summary.json").read_text())
    if (summary.get("reference_teacher") != "lookahead" or summary["lookahead_horizon"] != 4
            or summary["torch_version"] != str(torch.__version__) or summary["numpy_version"] != np.__version__
            or not np.array_equal(candidate, np.load(REFERENCE / "starting_candidate.npy", allow_pickle=False))):
        raise ValueError("Reference differs in candidate, settings, or environment. Use --fresh-reference.")
    with (REFERENCE / "original_teacher.csv").open(newline="", encoding="utf-8") as handle:
        saved = list(csv.DictReader(handle))
    by_case = {(int(row['map'])-1, int(row['scenario'])-1): row for row in saved}
    rows = []
    for case in scenarios:
        row = by_case[case]
        rows.append({"map": int(row['map']), "scenario": int(row['scenario']),
                     "fitness": float(row['fitness']), "collected": row['collected']=='True'})
    record = Record()
    record.data = json.loads((REFERENCE / "original_teacher_routes.json").read_text())
    return rows, record


def plots(output, scenarios, results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder = output / "plots"
    folder.mkdir()
    for map_index in sorted({m for m, s in scenarios}):
        scenario_ids = [s for m, s in scenarios if m == map_index]
        fig, axes = plt.subplots(len(scenario_ids), 2, figsize=(8, 3.3*len(scenario_ids)), squeeze=False)
        for row, scenario_index in enumerate(scenario_ids):
            for col, name in enumerate(['lookahead', 'waypoints']):
                scores, recording = results[name]
                score = next(x for x in scores if x['map']==map_index+1 and x['scenario']==scenario_index+1)
                ax = axes[row, col]
                udp._plot_trajectory_of_single_scenario(map_index, scenario_index, ax, recording)
                ax.set_title(f"{name} | scenario {scenario_index+1}\n{score['fitness']:.3f} | "
                             f"{'collected' if score['collected'] else 'missed'}", fontsize=10)
        fig.suptitle(f"Map {map_index+1}: four steps vs larger-view waypoints")
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        fig.savefig(folder / f"map_{map_index+1}.png", dpi=120)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, default=REFERENCE / "best_teacher_candidate.npy")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--replan-steps", type=int, default=6)
    parser.add_argument("--scenario-limit", type=int, default=30)
    parser.add_argument("--fresh-reference", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.replan_steps < 1 or not 1 <= args.scenario_limit <= 30:
        parser.error("Replan interval must be positive; scenario limit must be 1 to 30.")
    start = perf_counter()
    torch.set_num_threads(1)
    candidate = np.load(args.candidate, allow_pickle=False)
    check_setup(candidate)
    if args.check_only:
        return
    output = args.output or TEACHER_RESULTS / ("waypoint_comparison_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%fZ"))
    output.mkdir(parents=True, exist_ok=False)
    np.save(output / "source_candidate.npy", candidate)
    print("Results:", output, flush=True)
    scenarios = [(m, s) for m, items in enumerate(SCENARIO_POSITIONS) for s in range(len(items))][:args.scenario_limit]
    results, timing = {}, {}
    if not args.fresh_reference:
        results['lookahead'] = cached_reference(candidate, scenarios)
        timing['lookahead_seconds'] = None
        print("Reusing verified four-step reference: same candidate, settings, and library versions.", flush=True)
    else:
        rows, record = [], Record()
        reference_start = perf_counter()
        for m, s in scenarios:
            result = run_terrain_teacher_scenario(Rover(candidate.copy()), m, s, record, 4)
            rows.append({"map": m+1, "scenario": s+1, "fitness": scenario_score(result), "collected": float(result[0])==0})
        timing['lookahead_seconds'] = perf_counter()-reference_start
        results['lookahead'] = rows, record
    rows, record = [], Record()
    waypoint_start = perf_counter()
    for m, s in scenarios:
        result, stats = run_waypoint_scenario(Rover(candidate.copy()), m, s, record, args.replan_steps)
        row = {"map": m+1, "scenario": s+1, "fitness": scenario_score(result), "collected": float(result[0])==0, **stats}
        rows.append(row)
        print(f"Waypoints | map {m+1}, scenario {s+1} | fitness {row['fitness']:.6f} | "
              f"collected {row['collected']} | plans {row['plans']}/{row['controller_calls']} calls", flush=True)
    timing['waypoints_seconds'] = perf_counter()-waypoint_start
    results['waypoints'] = rows, record
    summary = {"scenario_count": len(scenarios), "source_candidate": str(args.candidate.resolve()),
               "reference_cached": not args.fresh_reference, "reference_run": str(REFERENCE.resolve()),
               "replan_steps": args.replan_steps, "grid_spacing": 8, "grid_shape": [9, 9],
               "timing": timing, "policies": {}, "torch_version": str(torch.__version__), "numpy_version": np.__version__}
    for name, (scores, recording) in results.items():
        write_csv(output / (name+'.csv'), scores)
        (output / (name+'_routes.json')).write_text(json.dumps(recording.data, default=lambda value: value.item()), encoding='utf-8')
        summary['policies'][name] = {"fitness": float(np.mean([x['fitness'] for x in scores])),
                                     "collected": sum(x['collected'] for x in scores)}
    summary['waypoint_plans'] = sum(x['plans'] for x in rows)
    summary['waypoint_controller_calls'] = sum(x['controller_calls'] for x in rows)
    summary['planning_failures'] = sum(x['planning_failures'] for x in rows)
    summary['near_target_fallbacks'] = sum(x['near_target_fallbacks'] for x in rows)
    summary['winner'] = min(summary['policies'], key=lambda name: summary['policies'][name]['fitness'])
    summary['note'] = ('Teacher diagnostics only; no weights or masks changed and no imitation training performed. '
                       'Grid costs and turning penalties are approximations, with a fixed post-command form during each plan. '
                       'Four-step steering is used near the target or when planning fails. All terrain samples come from '
                       'the current view. Same challenge scenarios, not unseen validation. A partial run is only a pilot.')
    plots(output, scenarios, results)
    summary['minutes'] = (perf_counter()-start)/60
    (output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(summary, indent=2), flush=True)
    if sys.platform == 'win32':
        import winsound
        winsound.MessageBeep()


if __name__ == '__main__':
    main()
