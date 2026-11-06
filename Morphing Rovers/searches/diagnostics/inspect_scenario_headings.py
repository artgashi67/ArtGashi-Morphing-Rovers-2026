"""Compare existing masks at sampled headings on a recorded teacher route.

No rover is driven: each comparison stays at the same recorded position.
Turning in place is hypothetical; the real simulator moves before turning.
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
from torchvision.transforms import InterpolationMode
from torchvision.transforms.functional import rotate

SEARCHES = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SEARCHES), str(SEARCHES / "predictive"), str(SEARCHES / "masks")]
from _paths import TEACHER_RESULTS
from inspect_teacher_masks import write_csv
from terrain_lookahead_teacher import local_mode_view
from morphing_udp import MAX_DV, Rover, SCENARIO_POSITIONS, VIEW_LEFT, udp, velocity_function, minimal_angle_diff

DEFAULT_RECORDING = TEACHER_RESULTS / "scenario_modes_20261106_104856_336110Z"


def plot_results(output, original_rows, summaries, factors, offsets, slow, threshold):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps = np.array([r["step"] for r in summaries])
    fig, (heat, timeline) = plt.subplots(2, 1, figsize=(13, 9), layout="constrained")
    image = heat.imshow(factors[:, :-1, :].max(axis=2).T, origin="lower", aspect="auto",
                        extent=(0.5, len(steps)+0.5, offsets[0]-7.5, offsets[-1]+7.5),
                        cmap="viridis", vmin=0, vmax=1)
    heat.axhline(0, color="white", linewidth=1, linestyle="--")
    heat.set(title="Best of the four masks at each sampled heading", ylabel="Heading offset from recorded heading (degrees)",
             yticks=np.arange(-180, 166, 45), xlabel="Recorded movement step")
    fig.colorbar(image, ax=heat, label="Best speed factor")
    for column, label, style in [
        ("current_heading_best_speed", "Best mask, recorded heading", "-"),
        ("best_within_45_speed", "Best mask and sampled heading within +/-45 degrees", "--"),
        ("best_any_heading_speed", "Best mask and any sampled heading", ":"),
    ]:
        timeline.plot(steps, [r[column] for r in summaries], style, label=label)
    timeline.axhline(threshold, color="grey", linestyle="--", label="Slow cutoff")
    timeline.scatter(steps[slow], [original_rows[i]["active_speed_factor"] for i in np.flatnonzero(slow)],
                     color="black", s=12, label="Recorded slow movement")
    timeline.set(xlabel="Recorded movement step", ylabel="Speed factor", ylim=(0, 1.05),
                 title="Same positions; different hypothetical orientations and modes")
    timeline.legend(fontsize=9)
    timeline.grid(alpha=0.2)
    fig.suptitle("Map 4, Scenario 2 heading diagnostic" if summaries[0]["map"] == 4 and summaries[0]["scenario"] == 2
                 else f"Map {summaries[0]['map']}, Scenario {summaries[0]['scenario']} heading diagnostic")
    fig.savefig(output / "heading_comparison.png", dpi=140)
    plt.close(fig)

    # Show three difficult positions so a single average cannot hide their differences.
    indices = sorted(np.flatnonzero(slow), key=lambda i: summaries[i]["best_any_heading_speed"])[:3]
    fig, axes = plt.subplots(len(indices), 1, figsize=(11, 3.1*len(indices)), squeeze=False, layout="constrained")
    for ax, i in zip(axes.flat, indices):
        for mode in range(4):
            ax.plot(offsets, factors[i, :-1, mode], label=f"Mask {mode}")
        ax.axvline(0, color="black", linewidth=1, linestyle="--")
        ax.axhline(threshold, color="grey", linestyle="--")
        ax.axvspan(-45, 45, alpha=0.08, color="green", label="Within +/-45 degrees")
        ax.set(title=f"Step {summaries[i]['step']}: even its best sampled heading gives {summaries[i]['best_any_heading_speed']:.3f}",
               xlabel="Heading offset (degrees)", ylabel="Speed factor", ylim=(0, 1.05))
        ax.legend(ncol=5, fontsize=8)
        ax.grid(alpha=0.2)
    fig.savefig(output / "difficult_heading_curves.png", dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recording", type=Path, default=DEFAULT_RECORDING)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    start = perf_counter()
    torch.set_num_threads(1)

    # 1. Use exactly the recorded candidate and positions, not another checkpoint.
    source = json.loads((args.recording / "summary.json").read_text())
    with (args.recording / "steps.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for field in ("step", "map", "scenario", "movement_mode"):
            row[field] = int(row[field])
        for field in ("x", "y", "heading_radians", "active_speed_factor", "best_speed_factor"):
            row[field] = float(row[field])
    m, s = source["map"]-1, source["scenario"]-1
    assert rows and all(r["map"] == m+1 and r["scenario"] == s+1 for r in rows)
    candidate = np.load(args.recording / "source_candidate.npy", allow_pickle=False)
    rover = Rover(candidate.copy())
    threshold = float(source["slow_threshold"])
    slow = np.array([r["active_speed_factor"] < threshold for r in rows])
    if not slow.any():
        parser.error("This recording has no slow steps at its saved threshold.")
    target = SCENARIO_POSITIONS[m][s][2:4].numpy()
    offsets = np.arange(-180.0, 180.0, 15.0)  # 24 directions; includes recorded heading.
    current_index = int(np.flatnonzero(offsets == 0)[0])
    samples, patch_arrays, factor_arrays, summaries = [], [], [], []
    max_baseline_error, max_rotation_error = 0.0, 0.0
    print(f"Checking {len(rows)} recorded positions: 24 heading offsets plus the exact target bearing.", flush=True)

    # 2. Rotate only the terrain observation available at each recorded position.
    with torch.no_grad():
        for row in rows:
            position = np.array([row["x"], row["y"]])
            heading = row["heading_radians"]
            landscape, original_patch = udp.env.extract_local_view(position, heading, m)
            target_vector = target-position
            bearing = float(np.arctan2(target_vector[1], target_vector[0]))
            target_offset = np.degrees(float(minimal_angle_diff(bearing, heading)))
            test_offsets = np.append(offsets, target_offset)
            patches, speeds = [], []
            for offset in test_offsets:
                angle = heading + np.radians(offset)
                patch = local_mode_view(landscape, position, position, angle)
                assert patch is not None
                values = np.array([float(velocity_function(mask, patch)) for mask in rover.form_masks])
                assert np.isfinite(values).all()
                # Independent full-observation rotation verifies the smaller crop.
                full = rotate(landscape.unsqueeze(0) * 255.0, float(90-np.degrees(angle)),
                              InterpolationMode.BILINEAR).squeeze(0)
                full = full[VIEW_LEFT-5:VIEW_LEFT+6, VIEW_LEFT-5:VIEW_LEFT+6]
                full = full-full[5, 5]+1
                reference = np.array([float(velocity_function(mask, full)) for mask in rover.form_masks])
                max_rotation_error = max(max_rotation_error, float(np.max(np.abs(values-reference))))
                patches.append(patch.numpy().copy())
                speeds.append(values)
            speeds = np.stack(speeds)
            baseline = np.array([float(velocity_function(mask, original_patch)) for mask in rover.form_masks])
            max_baseline_error = max(max_baseline_error, float(np.max(np.abs(speeds[current_index]-baseline))),
                                     abs(float(baseline.max())-row["best_speed_factor"]))
            assert abs(baseline[row["movement_mode"]]-row["active_speed_factor"]) < 1e-6
            patch_arrays.append(np.stack(patches))
            factor_arrays.append(speeds)

            # 3. Keep speed and progress toward the target separate: a fast
            # sideways/backwards heading is not necessarily a useful route.
            angles = heading + np.radians(test_offsets)
            alignment = np.cos(angles-bearing)
            best_speed = speeds.max(axis=1)
            best_mode = speeds.argmax(axis=1)
            near = np.abs(test_offsets) <= 45.000001
            toward = alignment >= np.cos(np.pi/4)-1e-9
            i_any = int(best_speed.argmax())
            i_near = int(np.argmax(np.where(near, best_speed, -np.inf)))
            i_toward = int(np.argmax(np.where(toward, best_speed, -np.inf)))
            # A useful direction has positive alignment, so its fastest mask
            # also maximizes progress among the four masks at that heading.
            i_progress = int(np.argmax(best_speed*alignment))
            summaries.append({
                "map": m+1, "scenario": s+1, "step": row["step"], "recorded_slow": bool(slow[len(summaries)]),
                "recorded_active_speed": row["active_speed_factor"],
                "current_heading_best_speed": float(best_speed[current_index]),
                "best_within_45_speed": float(best_speed[i_near]), "best_within_45_offset": float(test_offsets[i_near]),
                "best_any_heading_speed": float(best_speed[i_any]), "best_any_heading_offset": float(test_offsets[i_any]),
                "best_any_heading_mode": int(best_mode[i_any]),
                "best_target_sector_speed": float(best_speed[i_toward]),
                "best_target_sector_offset": float(test_offsets[i_toward]),
                "exact_target_bearing_best_speed": float(best_speed[-1]),
                "best_forward_progress_per_step": float(MAX_DV*best_speed[i_progress]*alignment[i_progress]),
                "best_forward_progress_offset": float(test_offsets[i_progress]),
            })
            for j, offset in enumerate(test_offsets):
                sample = {"step": row["step"], "heading_offset_degrees": float(offset),
                          "heading_degrees": float(np.degrees(angles[j])),
                          "exact_target_bearing_sample": j == len(offsets),
                          "within_45_of_recorded_heading": bool(near[j]),
                          "within_45_of_target_bearing": bool(toward[j]),
                          "best_speed_factor": float(best_speed[j]), "best_mode": int(best_mode[j]),
                          "best_mask_projected_progress": float(MAX_DV*best_speed[j]*alignment[j])}
                sample.update({f"mode_{k}_speed_factor": float(v) for k, v in enumerate(speeds[j])})
                samples.append(sample)

    assert max_baseline_error < 0.001 and max_rotation_error < 0.001
    assert np.array_equal(candidate, np.asarray(rover.chromosome))
    factors = np.stack(factor_arrays)
    any_best = factors.max(axis=(1, 2))
    near_best = np.array([r["best_within_45_speed"] for r in summaries])
    toward_best = np.array([r["best_target_sector_speed"] for r in summaries])
    current_best = factors[:, current_index, :].max(axis=1)
    assert np.all(any_best >= near_best) and np.all(near_best >= current_best-1e-9)
    summary = {
        "map": m+1, "scenario": s+1, "recording": str(args.recording.resolve()),
        "positions": len(rows), "slow_positions": int(slow.sum()), "slow_threshold": threshold,
        "heading_spacing_degrees": 15, "samples_per_position": len(offsets)+1,
        "slow_positions_reaching_threshold_within_45": int((slow & (near_best >= threshold)).sum()),
        "slow_positions_reaching_threshold_any_heading": int((slow & (any_best >= threshold)).sum()),
        "slow_positions_reaching_threshold_in_target_sector": int((slow & (toward_best >= threshold)).sum()),
        "slow_positions_remaining_below_threshold_all_sampled_headings": int((slow & (any_best < threshold)).sum()),
        "means_on_original_slow_positions": {
            "recorded_active": float(np.mean([r["active_speed_factor"] for r, is_slow in zip(rows, slow) if is_slow])),
            "current_heading_best": float(current_best[slow].mean()),
            "within_45_heading_best": float(near_best[slow].mean()),
            "any_sampled_heading_best": float(any_best[slow].mean()),
            "target_sector_heading_best": float(toward_best[slow].mean()),
        },
        "mask_norms": [float(mask.norm()) for mask in rover.form_masks],
        "verification": {"candidate_unchanged": True, "sampled_terrain_inside_recorded_view": True,
                         "maximum_baseline_speed_error": max_baseline_error,
                         "maximum_small_crop_vs_full_view_speed_error": max_rotation_error},
        "torch_version": str(torch.__version__), "numpy_version": np.__version__,
        "note": "Static same-position comparison, not a driving policy or an immediate legal maneuver. "
                "Movement precedes turning in the simulator. Maximum speed across masks ignores cooldown. "
                "A faster heading may point away from the target. Headings are sampled, not exhaustively optimized. "
                "No mask or network changed; no mission fitness gain has been demonstrated.",
    }
    output = args.output or TEACHER_RESULTS / ("scenario_headings_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%fZ"))
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "heading_samples.csv", samples)
    write_csv(output / "positions.csv", summaries)
    np.save(output / "source_candidate.npy", candidate)
    np.savez_compressed(output / "heading_patches.npz", patches=np.stack(patch_arrays), speed_factors=factors,
                        grid_offsets_degrees=offsets)
    persistent = slow & (any_best < threshold)
    np.savez_compressed(output / "persistent_slow_current_heading_patches.npz",
                        patches=np.stack(patch_arrays)[persistent, current_index],
                        speed_factors=factors[persistent, current_index],
                        recorded_steps=np.array([r["step"] for r in rows])[persistent])
    plot_results(output, rows, summaries, factors, offsets, slow, threshold)
    summary["minutes"] = (perf_counter()-start)/60
    (output / "summary.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    print("Results:", output, flush=True)
    if sys.platform == "win32":
        import winsound
        winsound.MessageBeep()


if __name__ == "__main__":
    main()
