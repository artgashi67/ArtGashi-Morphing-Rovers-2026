"""Compare each mask's unique contribution on the saved teacher terrain patches.

This reuses recorded speed factors; it does not rerun journeys or change masks.
"""

import argparse
import csv
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _paths import MASK_RESULTS as RESULTS


def analyze_contribution(speed_factors):
    """Return each mask's removal loss on the same collection of patches."""
    if speed_factors.ndim != 2 or speed_factors.shape[1] != 4:
        raise ValueError("Expected four mask speed factors per terrain patch.")
    if len(speed_factors) == 0 or not np.isfinite(speed_factors).all():
        raise ValueError("The recorded speed factors must be nonempty and finite.")

    best_with_all = speed_factors.max(axis=1)
    results = []

    for mask_index in range(4):
        # Remove this mask's column, then find the best of the remaining three.
        remaining_masks = np.delete(speed_factors, mask_index, axis=1)
        best_without_mask = remaining_masks.max(axis=1)

        # One loss for every recorded patch. Most can be zero because another
        # mask was already better, or can match the removed mask's performance.
        loss_per_patch = best_with_all - best_without_mask
        assert np.all(loss_per_patch >= 0)

        row = {
            "mask": mask_index,
            "mean_individual_speed_factor": float(speed_factors[:, mask_index].mean()),
            "mean_best_speed_without_mask": float(best_without_mask.mean()),
            "mean_removal_loss": float(loss_per_patch.mean()),
            "maximum_removal_loss": float(loss_per_patch.max()),
            # Ignore differences of at most 1e-7 in this descriptive count.
            "patches_with_loss_above_1e_7": int((loss_per_patch > 1e-7).sum()),
        }
        results.append(row)

    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recording", type=Path,
                        default=RESULTS / "teacher_masks_20261104_223151_305122Z")
    args = parser.parse_args()
    start = perf_counter()
    recording = args.recording
    with np.load(recording / "terrain_patches.npz", allow_pickle=False) as data:
        speed_factors = data["speed_factors"]
    results = analyze_contribution(speed_factors)
    best_with_all = speed_factors.max(axis=1)

    print(f"Recorded patches: {len(speed_factors):,}")
    print(f"Average best speed with all four masks: {best_with_all.mean():.6f}")
    print("\nMask | Individual average | Average loss on removal | Largest loss")
    for row in results:
        print(f"{row['mask']:>4} | {row['mean_individual_speed_factor']:>18.6f} | "
              f"{row['mean_removal_loss']:>23.6f} | {row['maximum_removal_loss']:.6f}")

    least_contribution = min(results, key=lambda row: row["mean_removal_loss"])
    print(f"\nSmallest average removal loss: mask {least_contribution['mask']}.")
    print("This ranks local terrain coverage on these recorded routes.")
    print("It does not measure mission fitness after actually replacing a mask.")

    report = recording / "mask_contribution.csv"
    with report.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

    print("Saved:", report)
    print(f"Total time: {perf_counter() - start:.2f} seconds", flush=True)
    if sys.platform == "win32":
        import winsound
        winsound.MessageBeep()


if __name__ == "__main__":
    main()
