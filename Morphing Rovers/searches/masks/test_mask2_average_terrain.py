"""Blend mask 2 toward the average of poorly matched recorded terrain patches.

First screen blends on every saved patch. Then compare the strongest screened
blend with the unchanged candidate on full teacher and neural-network journeys.
"""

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
sys.path.insert(0, str(SEARCHES))
from _paths import RESULTS, MASK_RESULTS
sys.path.insert(0, str(SEARCHES / "predictive"))
from test_predictive_teacher import run_teacher_scenario, scenario_score
from morphing_udp import MASK_SIZE, Rover, SCENARIO_POSITIONS, udp, velocity_function


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate_journeys(candidate, use_teacher, label):
    rover = Rover(candidate.copy())
    rows = []
    for map_index, scenarios in enumerate(SCENARIO_POSITIONS):
        for scenario_index in range(len(scenarios)):
            with torch.no_grad():
                if use_teacher:
                    result = run_teacher_scenario(rover, map_index, scenario_index)
                else:
                    result = udp.run_single_scenario(rover, map_index, scenario_index)
            row = {"map": map_index + 1, "scenario": scenario_index + 1,
                   "fitness": scenario_score(result), "collected": float(result[0]) == 0}
            rows.append(row)
            print(f"{label} | map {row['map']}, scenario {row['scenario']} | "
                  f"fitness {row['fitness']:.6f} | collected {row['collected']}", flush=True)
    return rows


def plot_masks(output, original, average, proposed):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for ax, values, title in zip(axes, [original, average, proposed],
                                 ["Original mask 2", "Mean of difficult patches", "Proposed mask 2"]):
        im = ax.imshow(values, cmap="terrain")
        ax.set_title(title)
        fig.colorbar(im, ax=ax, shrink=0.75)
    fig.suptitle("Values used in matching; each panel has its own colour scale")
    fig.savefig(output / "mask_comparison.png", dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recording", type=Path,
                        default=MASK_RESULTS / "teacher_masks_20261104_223151_305122Z")
    parser.add_argument("--candidate", type=Path, default=RESULTS / "kaggle" /
                        "learning_rate_comparison_20261104_185320_475817Z" / "best_candidate.npy")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--amounts", type=float, nargs="+", default=[0.1, 0.25, 0.5, 1.0])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check-only", action="store_true",
                        help="Save the average and screen blends without running any journeys.")
    args = parser.parse_args()
    if not 0 < args.threshold <= 1 or not args.amounts or any(not 0 <= a <= 1 for a in args.amounts):
        parser.error("Threshold must be in (0,1]; blending amounts must be in [0,1].")
    start = perf_counter()
    torch.set_num_threads(1)
    candidate = np.load(args.candidate, allow_pickle=False)
    source = np.load(args.recording / "source_candidate.npy", allow_pickle=False)
    with np.load(args.recording / "terrain_patches.npz", allow_pickle=False) as data:
        patches = data["patches"]
        factors = data["speed_factors"]
    if patches.shape != (len(factors), MASK_SIZE, MASK_SIZE) or factors.shape != (len(patches), 4):
        raise ValueError("Recorded patches and speed factors have incompatible shapes.")
    if not np.isfinite(patches).all() or not np.isfinite(factors).all():
        raise ValueError("Recordings contain non-finite values.")
    # Cached speed factors are valid only when all four masks match the recording.
    if not np.array_equal(Rover(candidate.copy()).form_masks.numpy(), Rover(source.copy()).form_masks.numpy()):
        raise ValueError("Candidate masks differ from the recorded masks. Record this candidate first.")

    best_before = factors.max(axis=1)
    difficult = best_before < args.threshold
    if not difficult.any():
        raise ValueError("No patches satisfy the difficulty cutoff.")
    # Average corresponding cells: (number of difficult patches, 11, 11) -> (11, 11).
    # Every difficult patch gets equal weight; slow journeys can contribute more.
    average = patches[difficult].mean(axis=0, dtype=np.float64)
    mask_index = 2
    first = mask_index * MASK_SIZE**2
    last = first + MASK_SIZE**2
    original = candidate[first:last].reshape(MASK_SIZE, MASK_SIZE).copy()
    lower, upper = (np.asarray(bound) for bound in udp.get_bounds())
    other_best = np.delete(factors, mask_index, axis=1).max(axis=1)
    terrain_tensors = torch.from_numpy(patches)
    output = args.output or MASK_RESULTS / ("mask2_average_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%fZ"))
    output.mkdir(parents=True, exist_ok=False)
    np.save(output / "starting_candidate.npy", candidate)
    np.save(output / "average_difficult_terrain.npy", average)
    np.save(output / "difficult_patch_indices.npy", np.flatnonzero(difficult))
    print(f"Averaging ALL {difficult.sum():,} patches with best speed below {args.threshold}.", flush=True)
    print("Results:", output, flush=True)
    screens = []
    proposed = candidate.copy()
    best_screen = float(best_before.mean())
    selected_amount = 0.0
    # Always include the unchanged baseline for comparison.
    for amount in sorted(set([0.0] + args.amounts)):
        trial = candidate.copy()
        blended = (1 - amount) * original + amount * average
        # The simulator stores masks as float32. Save those exact values too.
        trial[first:last] = blended.astype(np.float32).ravel()
        if not (np.isfinite(trial).all() and np.all(trial >= lower) and np.all(trial <= upper)):
            raise ValueError(f"Blend {amount} violates challenge bounds.")
        if amount == 0:
            new_factors = factors[:, mask_index]
        else:
            mask = torch.tensor(trial[first:last].reshape(MASK_SIZE, MASK_SIZE), dtype=torch.float32)
            with torch.no_grad():
                new_factors = np.array([float(velocity_function(mask, patch)) for patch in terrain_tensors])
        group_best = np.maximum(other_best, new_factors)
        if not np.isfinite(group_best).all():
            raise ValueError("Non-finite matching score.")
        row = {"amount": amount, "all_patch_group_mean": float(group_best.mean()),
               "difficult_patch_group_mean": float(group_best[difficult].mean()),
               "other_patch_group_mean": float(group_best[~difficult].mean()) if (~difficult).any() else None}
        screens.append(row)
        print(f"Blend {amount:.2f} | group average on all patches: {row['all_patch_group_mean']:.6f} | "
              f"difficult patches: {row['difficult_patch_group_mean']:.6f}", flush=True)
        if row["all_patch_group_mean"] > best_screen:
            best_screen, selected_amount, proposed = row["all_patch_group_mean"], amount, trial.copy()
    assert np.array_equal(proposed[:first], candidate[:first])
    assert np.array_equal(proposed[last:], candidate[last:])
    assert np.array_equal(np.asarray(Rover(proposed.copy()).chromosome), proposed)
    np.save(output / "proposed_candidate.npy", proposed)
    write_csv(output / "patch_screen.csv", screens)
    plot_masks(output, original, average, proposed[first:last].reshape(MASK_SIZE, MASK_SIZE))
    summary = {
        "candidate": str(args.candidate.resolve()), "recording": str(args.recording.resolve()),
        "patches": len(patches), "difficult_patches": int(difficult.sum()), "threshold": args.threshold,
        "selected_amount_by_patch_screen": selected_amount, "patch_screen": screens,
        "check_only": args.check_only,
        "note": "Average uses every difficult patch equally, including correlated neighboring steps. "
                "An average can cancel different slopes. Only the best screened blend gets journey testing; "
                "this does not establish the best blend by mission fitness. Same challenge maps, not unseen validation.",
    }
    best_network = candidate.copy()
    if not args.check_only:
        if selected_amount == 0:
            print("No blend improved recorded terrain coverage; keeping the original candidate.", flush=True)
            summary["decision"] = "keep original; no patch-screen improvement"
        else:
            summary["journeys"] = {}
            for use_teacher, policy in [(True, "teacher"), (False, "network")]:
                before_rows = evaluate_journeys(candidate, use_teacher, policy + " original")
                after_rows = evaluate_journeys(proposed, use_teacher, policy + " modified")
                write_csv(output / (policy + "_original.csv"), before_rows)
                write_csv(output / (policy + "_modified.csv"), after_rows)
                before = float(np.mean([r["fitness"] for r in before_rows]))
                after = float(np.mean([r["fitness"] for r in after_rows]))
                summary["journeys"][policy] = {
                    "original_fitness": before, "modified_fitness": after,
                    "original_collected": sum(r["collected"] for r in before_rows),
                    "modified_collected": sum(r["collected"] for r in after_rows),
                }
                if policy == "network":
                    if after < before:
                        best_network = proposed.copy()
                    summary["decision"] = "keep modified network" if after < before else "keep original network"
        # Only actual network fitness determines the retained exported candidate.
        np.save(output / "best_network_candidate.npy", best_network)
    summary["minutes"] = (perf_counter()-start)/60
    summary["torch_version"] = str(torch.__version__)
    summary["numpy_version"] = np.__version__
    (output / "summary.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    if sys.platform == "win32":
        import winsound
        winsound.MessageBeep()


if __name__ == "__main__":
    main()
