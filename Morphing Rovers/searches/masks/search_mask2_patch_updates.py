"""Propose small mask-2 updates from individual difficult recorded patches."""

import csv
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _paths import MASK_RESULTS
from morphing_udp import MASK_SIZE, Rover, udp, velocity_function


def propose_mask2(candidate, output, trials=16, amount=0.05, recording=None):
    recording = recording or MASK_RESULTS / "teacher_masks_20261104_223151_305122Z"
    if trials < 1 or not 0 < amount <= 1:
        raise ValueError("Trials must be positive and amount must be in (0,1].")
    with np.load(recording / "terrain_patches.npz", allow_pickle=False) as saved:
        patches, factors = saved["patches"], saved["speed_factors"]
    source = np.load(recording / "source_candidate.npy", allow_pickle=False)
    if not np.array_equal(Rover(source.copy()).form_masks.numpy(), Rover(candidate.copy()).form_masks.numpy()):
        raise ValueError("Recorded speed factors require identical starting masks.")
    with (recording / "steps.csv").open(newline="", encoding="utf-8") as handle:
        steps = list(csv.DictReader(handle))
    assert patches.shape == (len(steps), MASK_SIZE, MASK_SIZE)
    assert factors.shape == (len(steps), 4)
    baseline_best = factors.max(axis=1)
    # Pick one difficult representative per journey, then visit maps round-robin.
    # This avoids spending all trials on adjacent steps from a single journey.
    representatives = {}
    for i, row in enumerate(steps):
        if baseline_best[i] >= 0.5:
            continue
        key = (int(row["map"]), int(row["scenario"]))
        old = representatives.get(key)
        if old is None or baseline_best[i] < baseline_best[old]:
            representatives[key] = i
    pools = {}
    for (map_id, scenario_id), index in representatives.items():
        pools.setdefault(map_id, []).append(index)
    for values in pools.values():
        values.sort(key=lambda index: float(baseline_best[index]))
    chosen = []
    while len(chosen) < trials and any(pools.values()):
        for map_id in sorted(pools):
            if pools[map_id] and len(chosen) < trials:
                chosen.append(pools[map_id].pop(0))

    first, last = 2 * MASK_SIZE**2, 3 * MASK_SIZE**2
    best_candidate = candidate.copy()
    best_score = float(baseline_best.mean())
    original_score = best_score
    other_best = np.delete(factors, 2, axis=1).max(axis=1)
    lower, upper = (np.asarray(x) for x in udp.get_bounds())
    terrain_tensors = torch.from_numpy(patches)
    rows = []
    output.mkdir(parents=True, exist_ok=False)
    for trial_number, patch_index in enumerate(chosen, 1):
        trial = best_candidate.copy()
        current_mask = trial[first:last].reshape(MASK_SIZE, MASK_SIZE)
        changed = ((1 - amount) * current_mask + amount * patches[patch_index]).astype(np.float32)
        trial[first:last] = changed.ravel()
        valid = np.isfinite(trial).all() and np.all(trial >= lower) and np.all(trial <= upper)
        if not valid:
            raise ValueError("Patch update violates chromosome bounds.")
        with torch.no_grad():
            mask = torch.from_numpy(changed)
            speeds = np.array([float(velocity_function(mask, patch)) for patch in terrain_tensors])
        assert np.isfinite(speeds).all()
        score = float(np.maximum(other_best, speeds).mean())
        accepted = score > best_score + 1e-8
        if accepted:
            best_candidate, best_score = trial.copy(), score
        step = steps[patch_index]
        row = {"trial": trial_number, "patch_index": patch_index,
               "map": int(step["map"]), "scenario": int(step["scenario"]),
               "amount": amount, "trial_patch_score": score,
               "accepted_by_patch_screen": accepted, "best_patch_score": best_score}
        rows.append(row)
        print(f"Mask trial {trial_number}/{len(chosen)} | map {row['map']}, scenario {row['scenario']} | "
              f"coverage {score:.6f} | {'accept' if accepted else 'reject'}", flush=True)
    assert np.array_equal(best_candidate[:first], candidate[:first])
    assert np.array_equal(best_candidate[last:], candidate[last:])
    assert np.array_equal(np.asarray(Rover(best_candidate.copy()).chromosome), best_candidate)
    np.save(output / "proposed_candidate.npy", best_candidate)
    with (output / "trials.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])) if rows else None
        if writer:
            writer.writeheader()
            writer.writerows(rows)
    return best_candidate, {
        "trials": len(rows), "amount": amount,
        "accepted_updates": sum(row["accepted_by_patch_screen"] for row in rows),
        "original_patch_score": original_score, "proposed_patch_score": best_score,
        "note": "Patch-screen acceptance only. Full-journey fitness decides whether to retain the design.",
    }
