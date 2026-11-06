"""Test 25%, 50%, and 100% blends of one mask by full teacher mission fitness.

Same step-34 patch and original masks for every proposal. Recorded matching
does not filter candidates. The actual neural network is not evaluated here.
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

SEARCHES = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SEARCHES), str(SEARCHES / "diagnostics"), str(SEARCHES / "predictive")]
from _paths import MASK_RESULTS, TEACHER_RESULTS
from compare_masks_and_routes import run_arm, write_csv
from compare_waypoint_teachers import cached_reference
from morphing_udp import MASK_SIZE, Rover, SCENARIO_POSITIONS, udp

REFERENCE = MASK_RESULTS / "mask2_lookahead_updates_20261105_171752_582126Z"
PATCH_RECORDING = TEACHER_RESULTS / "scenario_headings_20261106_105844_598373Z"


def plot_map4(output, results, mask_index=2):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(5, len(results), figsize=(4*len(results), 16.5), squeeze=False)
    for column, (name, (_, scores, recording)) in enumerate(results.items()):
        for scenario in range(5):
            ax = axes[scenario, column]
            udp._plot_trajectory_of_single_scenario(3, scenario, ax, recording)
            row = next(r for r in scores if r["map"] == 4 and r["scenario"] == scenario+1)
            label = "Original masks" if name == "baseline" else name.replace("_", " ")+"%"
            ax.set_title(f"{label} | scenario {scenario+1}\n{row['fitness']:.3f} | "
                         f"{'collected' if row['collected'] else 'missed'}", fontsize=9)
    fig.suptitle(f"Map 4: larger mask-{mask_index} blends, same four-step teacher")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(output / "map4_comparison.png", dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--mask-index", type=int, choices=range(4), default=2,
                        help="Zero-based mask index; use 3 to test the form active at original step 34.")
    args = parser.parse_args()
    start = perf_counter()
    torch.set_num_threads(1)

    # All three proposals start from this SAME teacher reference.
    original = np.load(REFERENCE / "best_teacher_candidate.npy", allow_pickle=False)
    source = np.load(PATCH_RECORDING / "source_candidate.npy", allow_pickle=False)
    assert np.array_equal(original, source), "Patch recording uses a different candidate"
    with np.load(PATCH_RECORDING / "persistent_slow_current_heading_patches.npz", allow_pickle=False) as saved:
        index = np.flatnonzero(saved["recorded_steps"] == 34)
        assert len(index) == 1
        patch = saved["patches"][int(index[0])].copy()
    assert patch.shape == (MASK_SIZE, MASK_SIZE) and np.isfinite(patch).all()
    first, last = args.mask_index*MASK_SIZE**2, (args.mask_index+1)*MASK_SIZE**2
    old_mask = Rover(original.copy()).form_masks[args.mask_index].numpy().copy()
    lower, upper = (np.asarray(b) for b in udp.get_bounds())
    prefix = "map4_aggressive_" if args.mask_index == 2 else f"map4_aggressive_mask{args.mask_index}_"
    output = args.output or MASK_RESULTS / (prefix + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%fZ"))
    output.mkdir(parents=True, exist_ok=False)
    print("Results:", output, flush=True)
    np.save(output / "source_patch.npy", patch)
    np.save(output / "starting_teacher_candidate.npy", original)
    scenarios = [(m, s) for m, items in enumerate(SCENARIO_POSITIONS) for s in range(len(items))]
    assert len(scenarios) == 30

    # Use the cached reference only when candidate, horizon, and library
    # versions match; otherwise simulate the reference freshly.
    baseline_folder = output / "baseline"
    baseline_folder.mkdir()
    try:
        rows, record = cached_reference(original, scenarios)
    except (ValueError, FileNotFoundError):
        baseline = run_arm(original, "teacher", scenarios, baseline_folder, 4, "lookahead")
        cached = False
    else:
        baseline = ({"fitness": float(np.mean([r["fitness"] for r in rows])),
                     "collected": sum(r["collected"] for r in rows), "seconds": None}, rows, record)
        write_csv(baseline_folder / "teacher.csv", rows)
        (baseline_folder / "teacher_routes.json").write_text(json.dumps(record.data), encoding="utf-8")
        cached = True
    results, trials = {"baseline": baseline}, []
    best_name, best_candidate, best_fitness = "baseline", original.copy(), baseline[0]["fitness"]
    print(f"Baseline: {best_fitness:.9f} | collected {baseline[0]['collected']}/30 | cached {cached}", flush=True)

    for amount in (0.25, 0.50, 1.0):
        name = f"blend_{round(amount*100)}"
        folder = output / name
        folder.mkdir()
        trial = original.copy()
        changed = ((1-amount)*old_mask + amount*patch).astype(np.float32)
        trial[first:last] = changed.ravel()
        assert np.array_equal(trial[:first], original[:first]) and np.array_equal(trial[last:], original[last:])
        valid = bool(np.isfinite(trial).all() and np.all(trial >= lower) and np.all(trial <= upper))
        row = {"name": name, "amount": amount, "valid_bounds": valid, "fitness": None, "collected": None}
        trials.append(row)
        np.save(folder / "candidate.npy", trial)
        if not valid:
            print(f"{name}: outside bounds; not evaluated or clipped.", flush=True)
            continue
        assert np.array_equal(trial, np.asarray(Rover(trial.copy()).chromosome))
        print(f"Evaluating mask {args.mask_index}, {amount:.0%} blend on ALL 30 scenarios...", flush=True)
        result = run_arm(trial, "teacher", scenarios, folder, 4, "lookahead")
        results[name] = result
        row.update(fitness=result[0]["fitness"], collected=result[0]["collected"])
        if row["fitness"] < best_fitness:
            best_name, best_candidate, best_fitness = name, trial.copy(), row["fitness"]
        # Preserve completed evaluations even if a later run is interrupted.
        (folder / "summary.json").write_text(json.dumps(row, indent=2)+"\n", encoding="utf-8")
        np.save(output / "best_teacher_candidate.npy", best_candidate)
        print(f"Completed {name}: {row['fitness']:.9f}, {row['collected']}/30 | best {best_name}", flush=True)

    np.save(output / "best_teacher_candidate.npy", best_candidate)
    comparisons = []
    for name, (_, scores, _) in results.items():
        if name == "baseline":
            continue
        for before, after in zip(baseline[1], scores):
            assert (before["map"], before["scenario"]) == (after["map"], after["scenario"])
            comparisons.append({"proposal": name, "map": before["map"], "scenario": before["scenario"],
                                "original_fitness": before["fitness"], "trial_fitness": after["fitness"],
                                "difference": after["fitness"]-before["fitness"],
                                "original_collected": before["collected"], "trial_collected": after["collected"]})
    write_csv(output / "trials.csv", trials)
    if comparisons:
        write_csv(output / "comparisons.csv", comparisons)
    plot_map4(output, results, args.mask_index)
    summary = {
        "scenario_count": 30, "mask_index": args.mask_index, "source_step": 34, "amounts": [0.25, 0.50, 1.0],
        "lookahead_horizon": 4, "teacher_reference_cached": cached,
        "arms": {name: values[0] for name, values in results.items()},
        "trials": trials, "winner": best_name, "best_fitness": best_fitness,
        "actual_network_evaluated": False, "torch_version": str(torch.__version__), "numpy_version": np.__version__,
        "minutes": (perf_counter()-start)/60,
        "note": "Each valid proposal is evaluated on all 30 known challenge cases, regardless of recorded matching. "
                f"Only mask {args.mask_index} changes; all proposals start from the same original masks. Source patch stays fixed. "
                "Selection uses full mean mission fitness, lower is better. Same challenge cases, not unseen validation. "
                "Teacher result requires steering override; it is not an actual-network score. "
                "No neural training or actual-network evaluation was performed. Existing champion files are not overwritten.",
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    if sys.platform == "win32":
        import winsound
        winsound.MessageBeep()


if __name__ == "__main__":
    main()
