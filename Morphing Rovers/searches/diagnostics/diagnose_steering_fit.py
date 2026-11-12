"""Offline check of optimization versus frozen steering-feature limitations.

Solve the current raw-MSE output fit directly, with the same scenario weighting
and chromosome bounds. This is a training-data diagnostic, not a journey test.
"""

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import lsq_linear

SEARCHES = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SEARCHES))
from _paths import PREDICTIVE_RESULTS

REFERENCE = PREDICTIVE_RESULTS / "four_step_steering_20261106_144038_138607Z"


def main():
    started = perf_counter()
    with np.load(REFERENCE / "training_examples.npz", allow_pickle=False) as data:
        features = data["features"].astype(np.float64)
        targets = data["teacher_targets"].astype(np.float64)
        case_ids = data["case_ids"].copy()
    assert features.shape == (len(targets), 40) and set(case_ids) == set(range(30))
    counts = np.bincount(case_ids, minlength=30)
    weights = 1 / (30 * counts[case_ids])
    matrix = np.column_stack([features, np.ones(len(targets))])
    design = matrix * np.sqrt(weights[:, None])
    response = targets * np.sqrt(weights)
    coefficients, _, rank, singular_values = np.linalg.lstsq(design, response, rcond=None)
    unconstrained = coefficients.copy()
    if np.max(abs(coefficients)) > 100:
        fit = lsq_linear(design, response, bounds=(-100, 100), method="bvls", tol=1e-12, max_iter=1000)
        assert fit.success, fit.message
        coefficients = fit.x
        solver = {"bounded_solver_used": True, "success": bool(fit.success), "optimality": float(fit.optimality), "iterations": fit.nit}
    else:
        solver = {"bounded_solver_used": False, "success": True,
                  "note": "Unconstrained minimum already satisfies all coefficient bounds."}
    raw = matrix @ coefficients
    raw_mse = float(np.sum(weights * (raw-targets)**2))
    command_mse = float(np.sum(weights * (np.clip(raw,-1,1)-targets)**2))
    turn_mae = float(45*np.sum(weights * abs(np.clip(raw,-1,1)-targets)))
    prior = json.loads((REFERENCE / "summary.json").read_text())
    adam = next(t for t in prior["trials"] if t["epoch"] == 100)
    assert raw_mse <= adam["raw_mse"] + 1e-6
    assert np.isfinite(coefficients).all() and np.max(abs(coefficients)) <= 100 + 1e-8
    # A different, independently computed expression checks the reported objective.
    assert abs(raw_mse - np.linalg.norm(design @ coefficients - response)**2) < 1e-10
    result = {
        "examples": len(targets), "features": 40, "trainable_coefficients": 41,
        "objective": "Raw steering MSE, each of the 30 recorded scenarios equally weighted",
        "starting_raw_mse": prior["before_training"]["raw_mse"],
        "adam_100_raw_mse": adam["raw_mse"], "least_squares_raw_mse": raw_mse,
        "least_squares_command_mse": command_mse, "least_squares_turn_mae_degrees": turn_mae,
        "raw_mse_reduction_from_adam_percent": 100*(adam["raw_mse"]-raw_mse)/adam["raw_mse"],
        "design_rank": int(rank), "design_columns": 41,
        "condition_number": float(singular_values[0]/singular_values[-1]),
        "unconstrained_maximum_absolute_coefficient": float(np.max(abs(unconstrained))),
        "bounded_maximum_absolute_coefficient": float(np.max(abs(coefficients))),
        "feature_fraction_abs_above_099": float(np.mean(abs(features) > .99)),
        "feature_standard_deviation_minimum": float(features.std(axis=0).min()),
        "feature_standard_deviation_maximum": float(features.std(axis=0).max()),
        "solver": solver,
        "dataset_sha256": hashlib.sha256((REFERENCE / "training_examples.npz").read_bytes()).hexdigest(),
        "numpy_version": np.__version__,
        "note": "No simulator runs, no exported candidate, and no checkpoint promotion. "
                "Minimum applies to this fixed dataset, features, raw-MSE objective and coefficient bounds. "
                "It does not establish best journey fitness or unseen-state generalization.",
        "seconds": perf_counter()-started,
    }
    output = PREDICTIVE_RESULTS / ("steering_fit_diagnostic_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%fZ"))
    output.mkdir(parents=True)
    (output / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    np.savez_compressed(output / "fit_coefficients.npz", coefficients=coefficients, case_ids=case_ids,
                        predicted_raw=raw, targets=targets, scenario_weights=weights)
    print(json.dumps(result, indent=2))
    print("Results:", output)


if __name__ == "__main__":
    main()
