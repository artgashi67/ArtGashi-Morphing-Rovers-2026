"""Screen small mask-2 changes on difficult Map 4 terrain, then test missions.

Only one mask changes. Every trial starts from the same teacher candidate.
Teacher and actual-network winners are selected independently on all 30 cases.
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
sys.path[:0] = [str(SEARCHES), str(SEARCHES / "diagnostics"), str(SEARCHES / "predictive")]
from _paths import MASK_RESULTS, TEACHER_RESULTS
from compare_masks_and_routes import run_arm, save_plots, write_csv
from compare_waypoint_teachers import cached_reference
from morphing_udp import MASK_SIZE, Rover, SCENARIO_POSITIONS, udp, velocity_function

REFERENCE = MASK_RESULTS / "mask2_lookahead_updates_20261105_171752_582126Z"
GLOBAL_RECORDING = MASK_RESULTS / "lookahead_masks_20261105_170833_781606Z"
LOCAL_RECORDING = TEACHER_RESULTS / "scenario_modes_20261106_104856_336110Z"
HEADING_RECORDING = TEACHER_RESULTS / "scenario_headings_20261106_105844_598373Z"


def score_mask(mask, patches):
    """Use the simulator's actual speed formula for every recorded patch."""
    form = torch.from_numpy(np.asarray(mask, dtype=np.float32))
    with torch.no_grad():
        return np.array([float(velocity_function(form, patch)) for patch in patches])


def propose(candidate, output):
    with np.load(GLOBAL_RECORDING / "terrain_patches.npz", allow_pickle=False) as saved:
        global_patches = torch.from_numpy(saved["patches"].copy())
        global_factors = saved["speed_factors"].astype(float)
    with np.load(HEADING_RECORDING / "persistent_slow_current_heading_patches.npz", allow_pickle=False) as saved:
        hard_patches = saved["patches"].copy()
        hard_factors = saved["speed_factors"].copy()
        recorded_steps = saved["recorded_steps"].copy()
    with (LOCAL_RECORDING / "steps.csv").open(newline="", encoding="utf-8") as handle:
        positions = {int(r["step"]): np.array([float(r["x"]), float(r["y"])]) for r in csv.DictReader(handle)}

    masks = Rover(candidate.copy()).form_masks.numpy()
    for recording in (GLOBAL_RECORDING, LOCAL_RECORDING, HEADING_RECORDING):
        source = np.load(recording / "source_candidate.npy", allow_pickle=False)
        assert np.array_equal(masks, Rover(source.copy()).form_masks.numpy()), "Recording uses different masks"
    assert global_factors.shape == (len(global_patches), 4)
    assert hard_patches.shape == (len(recorded_steps), MASK_SIZE, MASK_SIZE)
    assert hard_factors.shape == (len(hard_patches), 4) and len(hard_patches) > 0
    hard_tensors = torch.from_numpy(hard_patches)
    assert np.allclose(score_mask(masks[2], hard_tensors), hard_factors[:, 2], rtol=0, atol=1e-6)
    assert np.allclose(score_mask(masks[2], global_patches), global_factors[:, 2], rtol=0, atol=1e-7)

    # Choose at most four separated difficult examples, not the average of all
    # patches. Nearby observations overlap; 22 units is two mask widths.
    chosen = []
    for i in np.argsort(hard_factors.max(axis=1), kind="stable"):
        if all(np.linalg.norm(positions[int(recorded_steps[i])] - positions[int(recorded_steps[j])]) >= 22
               for j in chosen):
            chosen.append(int(i))
        if len(chosen) == 4:
            break
    lower, upper = (np.asarray(bound) for bound in udp.get_bounds())
    first, last = 2*MASK_SIZE**2, 3*MASK_SIZE**2
    base_global = float(global_factors.max(axis=1).mean())
    base_hard = float(hard_factors.max(axis=1).mean())
    global_other = np.delete(global_factors, 2, axis=1).max(axis=1)
    hard_other = np.delete(hard_factors, 2, axis=1).max(axis=1)
    best, best_hard, best_global, selected = candidate.copy(), base_hard, base_global, None
    trials = []
    for patch_index in chosen:
        for amount in (0.02, 0.05, 0.10):
            trial = candidate.copy()  # Fresh original for EVERY proposal.
            changed = ((1-amount)*masks[2] + amount*hard_patches[patch_index]).astype(np.float32)
            trial[first:last] = changed.ravel()
            valid = bool(np.isfinite(trial).all() and np.all(trial >= lower) and np.all(trial <= upper))
            row = {"trial": len(trials)+1, "source_step": int(recorded_steps[patch_index]), "amount": amount,
                   "valid_bounds": valid, "difficult_group_speed": None, "global_group_speed": None,
                   "passes_global_screen": False, "selected_so_far": False}
            if valid:
                global_score = float(np.maximum(global_other, score_mask(changed, global_patches)).mean())
                hard_score = float(np.maximum(hard_other, score_mask(changed, hard_tensors)).mean())
                passes = global_score >= base_global - 1e-8
                row.update(difficult_group_speed=hard_score, global_group_speed=global_score,
                           passes_global_screen=passes)
                if passes and hard_score > best_hard + 1e-8:
                    best, best_hard, best_global = trial.copy(), hard_score, global_score
                    selected = {"trial": row["trial"], "source_step": row["source_step"], "amount": amount}
                    row["selected_so_far"] = True
                print(f"Patch trial {row['trial']}/{3*len(chosen)} | step {row['source_step']} | blend {amount:.0%} | "
                      f"difficult {hard_score:.6f} | broader {global_score:.6f} | "
                      f"{'passes' if passes else 'reject: broader matching worse'}", flush=True)
            else:
                print(f"Patch trial {row['trial']} rejected: bounds.", flush=True)
            trials.append(row)
    assert np.array_equal(best[:first], candidate[:first]) and np.array_equal(best[last:], candidate[last:])
    assert np.array_equal(best, np.asarray(Rover(best.copy()).chromosome))
    write_csv(output / "patch_trials.csv", trials)
    np.save(output / "proposed_candidate.npy", best)
    return best, {
        "mask_index": 2, "representative_steps": [int(recorded_steps[i]) for i in chosen],
        "minimum_representative_separation": 22, "amounts": [0.02, 0.05, 0.10],
        "difficult_patch_count": len(hard_patches), "broader_patch_count": len(global_patches),
        "baseline_difficult_group_speed": base_hard, "proposed_difficult_group_speed": best_hard,
        "baseline_broader_group_speed": base_global, "proposed_broader_group_speed": best_global,
        "selected_proposal": selected,
        "note": "Screen scores are mean best-of-four speed factors on fixed recorded patches. "
                "The broader average must not decrease, but individual patches can worsen. "
                "Screened matching does not guarantee better missions. Nearby source patches overlap.",
    }


def plot_mask_change(output, original, modified):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    old = Rover(original.copy()).form_masks[2].numpy()
    new = Rover(modified.copy()).form_masks[2].numpy()
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    lower, upper = float(min(old.min(), new.min())), float(max(old.max(), new.max()))
    for ax, values, title in zip(axes[:2], (old, new), ("Original mask 2", "Proposed mask 2")):
        im = ax.imshow(values, cmap="terrain", vmin=lower, vmax=upper)
        ax.set_title(title)
        fig.colorbar(im, ax=ax, shrink=0.75)
    delta = new-old
    limit = max(float(np.abs(delta).max()), 1e-9)
    im = axes[2].imshow(delta, cmap="RdBu_r", vmin=-limit, vmax=limit)
    axes[2].set_title("Change (proposed minus original)")
    fig.colorbar(im, ax=axes[2], shrink=0.75)
    fig.savefig(output / "mask_change.png", dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    start = perf_counter()
    torch.set_num_threads(1)
    candidate = np.load(REFERENCE / "best_teacher_candidate.npy", allow_pickle=False)
    network_reference = np.load(REFERENCE / "best_network_candidate.npy", allow_pickle=False)
    first, last = 2*MASK_SIZE**2, 3*MASK_SIZE**2
    assert np.array_equal(candidate[:first], network_reference[:first])
    assert np.array_equal(candidate[last:], network_reference[last:])
    output = args.output or MASK_RESULTS / ("map4_specialist_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%fZ"))
    output.mkdir(parents=True, exist_ok=False)
    print("Results:", output, flush=True)
    np.save(output / "starting_teacher_candidate.npy", candidate)
    np.save(output / "starting_network_candidate.npy", network_reference)
    modified, screen = propose(candidate, output)
    plot_mask_change(output, candidate, modified)
    summary = {"scenario_count": 30, "mask_screen": screen, "lookahead_horizon": 4,
               "torch_version": str(torch.__version__), "numpy_version": np.__version__}
    (output / "screen_summary.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
    if screen["selected_proposal"] is None:
        summary.update(decision="No proposal passed the patch screen; retain existing champions.",
                       mission_evaluations=0, scenario_count=0)
        np.save(output / "best_teacher_candidate.npy", candidate)
        np.save(output / "best_network_candidate.npy", network_reference)
    else:
        scenarios = [(m, s) for m, items in enumerate(SCENARIO_POSITIONS) for s in range(len(items))]
        arm_results = {}
        try:
            rows, record = cached_reference(candidate, scenarios)
        except (ValueError, FileNotFoundError):
            arm_results["original_teacher"] = run_arm(candidate, "original_teacher", scenarios, output, 4, "lookahead")
            summary["teacher_reference_cached"] = False
        else:
            write_csv(output / "original_teacher.csv", rows)
            (output / "original_teacher_routes.json").write_text(json.dumps(record.data), encoding="utf-8")
            arm_results["original_teacher"] = ({"fitness": float(np.mean([r["fitness"] for r in rows])),
                                                "collected": sum(r["collected"] for r in rows), "seconds": None}, rows, record)
            summary["teacher_reference_cached"] = True
            print("Reusing verified teacher reference: identical candidate and library versions.", flush=True)
        for name, design in [("mask_teacher", modified), ("original_network", network_reference), ("mask_network", modified)]:
            arm_results[name] = run_arm(design, name, scenarios, output, 4, "lookahead")
        summary["arms"] = {name: values[0] for name, values in arm_results.items()}
        keep_teacher = summary["arms"]["mask_teacher"]["fitness"] < summary["arms"]["original_teacher"]["fitness"]
        keep_network = summary["arms"]["mask_network"]["fitness"] < summary["arms"]["original_network"]["fitness"]
        np.save(output / "best_teacher_candidate.npy", modified if keep_teacher else candidate)
        np.save(output / "best_network_candidate.npy", modified if keep_network else network_reference)
        summary["retained_teacher_masks"] = "proposed mask" if keep_teacher else "original teacher masks"
        summary["retained_network"] = "proposed mask" if keep_network else "previous best network mask"
        summary["note"] = ("Teacher and network compared separately on all 30 known challenge cases; not unseen validation. "
                           "Teacher steering rule and weights are fixed; only mask 2 can change. "
                           "Network reference uses the current 3.350656 candidate, not the older 3.380891 candidate. "
                           "Matching screen is a proxy; full fitness selects winners. No neural training was performed.")
        save_plots(output, arm_results, scenarios, "lookahead")
    summary["minutes"] = (perf_counter()-start)/60
    (output / "summary.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    if sys.platform == "win32":
        import winsound
        winsound.MessageBeep()


if __name__ == "__main__":
    main()
