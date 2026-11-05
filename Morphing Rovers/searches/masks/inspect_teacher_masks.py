"""Record how all four existing masks match terrain on direct-teacher journeys.

This observes the existing mode policy and replaces only steering with the
predictive teacher. It does not change any mask or train/export a new controller.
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
from _paths import BASELINES, MASK_RESULTS as RESULTS
sys.path.insert(0, str(SEARCHES / "predictive"))
from train_predictive_all_scenarios import predictive_steering, scenario_score
from morphing_udp import MAX_DV, Rover, SCENARIO_POSITIONS, udp, velocity_function


def record_scenario(rover, map_index, scenario_index, patches, factors, rows):
    target = SCENARIO_POSITIONS[map_index][scenario_index][2:4]
    scenario_start = len(rows)

    def observe_and_steer(controller, inputs, output):
        mode_command, steering, memory = output
        _, terrain = udp.env.extract_local_view(
            rover.position, rover.angle, map_index
        )
        # Every mask sees the SAME rotated, centre-relative 11 x 11 patch.
        speeds = np.array([
            float(velocity_function(mask, terrain)) for mask in rover.form_masks
        ], dtype=np.float32)
        assert np.isfinite(speeds).all(), "Non-finite mask speed factor"
        active = int(rover.current_mode)
        best = int(np.argmax(speeds))
        index = len(rows)
        patches.append(terrain.detach().cpu().numpy().copy())
        factors.append(speeds)
        row = {
            "patch_index": index,
            "map": map_index + 1,
            "scenario": scenario_index + 1,
            "step": index - scenario_start + 1,
            "x": float(rover.position[0]),
            "y": float(rover.position[1]),
            "heading_radians": float(rover.angle),
            # Movement uses this mode's speed BEFORE a possible mode switch.
            "movement_mode": active,
            "cooldown_before_command": int(rover.cooldown),
            "morph_requested": bool(mode_command.item() > 0),
            "best_mode_first_on_tie": best,
            "active_speed_factor": float(speeds[active]),
            "best_speed_factor": float(speeds[best]),
            "available_speed_gap": float(speeds[best] - speeds[active]),
        }
        row.update({f"mode_{m}_speed_factor": float(v) for m, v in enumerate(speeds)})
        rows.append(row)
        command = predictive_steering(
            (target - rover.position).detach().cpu().numpy(),
            float(rover.angle), float(speeds[active]),
        )
        return mode_command, torch.full_like(steering, command), memory

    hook = rover.Control.register_forward_hook(observe_and_steer)
    try:
        with torch.no_grad():
            result = udp.run_single_scenario(rover, map_index, scenario_index)
    finally:
        hook.remove()
    return {
        "map": map_index + 1,
        "scenario": scenario_index + 1,
        "movement_steps": len(rows) - scenario_start,
        "fitness": scenario_score(result),
        "collected": float(result[0]) == 0,
    }


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_weakest(output, patches, factors, rows, order, count=12):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    count = min(count, len(order))
    fig, axes = plt.subplots((count + 2) // 3, 3, figsize=(15, 4.6 * ((count + 2) // 3)), squeeze=False)
    for ax, index in zip(axes.flat, order[:count]):
        row = rows[index]
        im = ax.imshow(patches[index], cmap="terrain", origin="upper")
        ax.set_title(
            f"Patch {index}: map {row['map']}, scenario {row['scenario']}, step {row['step']}\n"
            + " / ".join(f"M{m}: {v:.3f}" for m, v in enumerate(factors[index])),
            fontsize=9,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(im, ax=ax, shrink=0.7)
    for ax in list(axes.flat)[count:]:
        ax.axis("off")
    fig.suptitle("Lowest best-available speed factors: all four masks struggle here\n"
                 "Colours show the actual mode-view values; scales differ per patch. Nearby steps may look similar.")
    fig.subplots_adjust(top=0.92, bottom=0.03, left=0.03, right=0.97,
                        hspace=0.35, wspace=0.25)
    fig.savefig(output / "weakest_patches.png", dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, default=BASELINES / "baseline_6_649377.npy",
                        help="Default matches the original direct-teacher experiment.")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--poor-threshold", type=float, default=0.5,
                        help="Descriptive cutoff for best speed factor; not an optimization target.")
    parser.add_argument("--scenario-limit", type=int, default=30,
                        help="Use 1 for a quick check; default covers all 30 scenarios.")
    args = parser.parse_args()
    if not 0 <= args.poor_threshold <= 1 or not 1 <= args.scenario_limit <= 30:
        parser.error("Threshold must be in [0,1]; scenario limit must be in [1,30].")
    start = perf_counter()
    torch.set_num_threads(1)
    candidate = np.load(args.candidate, allow_pickle=False)
    rover = Rover(candidate.copy())
    output = args.output or RESULTS / ("teacher_masks_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%fZ"))
    output.mkdir(parents=True, exist_ok=False)
    np.save(output / "source_candidate.npy", candidate)
    patches, factors, rows, scenarios = [], [], [], []
    print("Recording all four masks on direct predictive-teacher journeys.", flush=True)
    print("Source:", args.candidate, flush=True)
    print("Results:", output, flush=True)
    for map_index, map_scenarios in enumerate(SCENARIO_POSITIONS):
        for scenario_index in range(len(map_scenarios)):
            if len(scenarios) >= args.scenario_limit:
                break
            result = record_scenario(rover, map_index, scenario_index, patches, factors, rows)
            scenarios.append(result)
            print(f"Map {result['map']}, scenario {result['scenario']} | "
                  f"{result['movement_steps']} patches | fitness {result['fitness']:.6f} | "
                  f"collected {result['collected']}", flush=True)
    patches = np.stack(patches)
    factors = np.stack(factors)
    best = factors.max(axis=1)
    active = np.array([r["movement_mode"] for r in rows])
    active_speeds = factors[np.arange(len(rows)), active]
    assert patches.shape == (len(rows), 11, 11)
    assert factors.shape == (len(rows), 4)
    assert np.all(best >= active_speeds)
    assert sum(s["movement_steps"] for s in scenarios) == len(rows)
    assert np.array_equal(candidate, np.asarray(rover.chromosome)), "Diagnostic changed the design"
    order = np.argsort(best, kind="stable")
    # All raw samples stay available for later mask fitting without rerunning.
    np.savez_compressed(output / "terrain_patches.npz", patches=patches, speed_factors=factors)
    write_csv(output / "steps.csv", rows)
    write_csv(output / "weakest_patches.csv", [rows[i] for i in order[:min(100, len(rows))]])
    write_csv(output / "scenario_scores.csv", scenarios)
    tied_best = np.isclose(factors, best[:, None], rtol=0, atol=1e-7)
    first_best = factors.argmax(axis=1)
    per_mode = [{
        "mode": m,
        "movement_steps": int((active == m).sum()),
        "best_steps_first_on_tie": int((first_best == m).sum()),
        "best_steps_including_ties": int(tied_best[:, m].sum()),
        "mean_speed_factor_on_all_patches": float(factors[:, m].mean()),
    } for m in range(4)]
    write_csv(output / "mask_usage.csv", per_mode)
    summary = {
        "source_candidate": str(args.candidate.resolve()),
        "scenarios": len(scenarios), "patches": len(rows),
        "teacher_fitness": float(np.mean([s["fitness"] for s in scenarios])),
        "collected": sum(s["collected"] for s in scenarios),
        "mean_active_speed_factor": float(active_speeds.mean()),
        "mean_best_available_speed_factor": float(best.mean()),
        "mean_available_speed_gap": float((best-active_speeds).mean()),
        "poor_threshold": args.poor_threshold,
        "patches_below_threshold_even_with_best_mask": int((best < args.poor_threshold).sum()),
        "best_speed_quantiles": {str(q): float(np.quantile(best, q)) for q in [0, 0.1, 0.5, 0.9, 1]},
        "mask_usage": per_mode,
        "torch_version": str(torch.__version__), "numpy_version": np.__version__,
        "minutes": (perf_counter()-start)/60,
        "note": "Direct teacher diagnostic. Per-step frequencies weight slow/long journeys more heavily. "
                "Unused on these routes does not mean useless elsewhere. Available gap ignores morph cooldown. "
                "Movement uses the pre-switch mode; no masks or controller weights were changed.",
    }
    plot_weakest(output, patches, factors, rows, order)
    summary["minutes"] = (perf_counter()-start)/60
    (output / "summary.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    print("Inspect mask_usage.csv and weakest_patches.png first.", flush=True)
    if sys.platform == "win32":
        import winsound
        winsound.MessageBeep()


if __name__ == "__main__":
    main()
