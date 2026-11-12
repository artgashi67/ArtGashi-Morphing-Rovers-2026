"""Find exact fixed-feature fits and the cost of forcing one approach target.

Use the shared experiment-46 dataset and its saved ordinary/near-x3 weights.
Solve weighted raw-steering least squares, then enforce the verified movement-
395 command with one linear equality. Check stationarity, bounds and an
independent null-space solution. No candidate exports or rover journeys.
"""

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import null_space

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _paths import PREDICTIVE_RESULTS, WORKING_BASELINE

REFERENCE = PREDICTIVE_RESULTS / "approach_weighting_20261112_155222_045021Z"
LIMIT = 100.


def write_csv(path, rows):
    import csv
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def metrics(coefficients, design, targets, weights, common, near, probe):
    raw = design @ coefficients
    command = np.clip(raw, -1, 1)
    other = np.arange(len(targets)) != probe
    other_weights = weights[other]/weights[other].sum()
    near_weights = common[near]/common[near].sum()
    return {"objective_raw_mse": float(np.sum(weights*(raw-targets)**2)),
            "common_raw_mse": float(np.sum(common*(raw-targets)**2)),
            "common_command_mse": float(np.sum(common*(command-targets)**2)),
            "common_turn_mae_degrees": float(np.sum(common*abs(command-targets))*45),
            "near_turn_mae_degrees": float(np.sum(near_weights*abs(command[near]-targets[near]))*45),
            "other_examples_raw_mse": float(np.sum(other_weights*(raw[other]-targets[other])**2)),
            "other_examples_turn_mae_degrees": float(np.sum(other_weights*abs(command[other]-targets[other]))*45),
            "critical_raw_command": float(raw[probe]), "critical_turn_degrees": float(command[probe]*45),
            "critical_turn_error_degrees": float(abs(command[probe]-targets[probe])*45),
            "maximum_abs_coefficient": float(np.max(abs(coefficients)))}


def solve(design, targets, weights, probe):
    weighted = design*np.sqrt(weights[:, None])
    response = targets*np.sqrt(weights)
    u, singular, vt = np.linalg.svd(weighted, full_matrices=False)
    rank = int(np.linalg.matrix_rank(weighted))
    assert rank == design.shape[1] == 41
    best = vt.T @ ((u.T @ response)/singular)
    constraint, target = design[probe], targets[probe]
    # SVD applies (A.T A)^-1 to the constraint vector without explicitly
    # inverting the poorly conditioned normal matrix.
    direction = vt.T @ ((vt @ constraint)/(singular**2))
    multiplier = float((target-constraint@best)/(constraint@direction))
    forced = best + multiplier*direction
    # For this recorded problem both unconstrained solutions are inside the
    # chromosome box, hence also globally optimal for the bounded problems.
    assert np.max(abs(best)) <= LIMIT and np.max(abs(forced)) <= LIMIT, "Coefficient bounds active; this closed-form solver needs a bounded extension"
    gradient = weighted.T @ (weighted@best-response)
    forced_gradient = weighted.T @ (weighted@forced-response)
    normal_residual = float(np.max(abs(gradient)))
    stationarity = float(np.max(abs(forced_gradient-multiplier*constraint)))
    assert normal_residual < 1e-8 and stationarity < 1e-8
    equality_error = abs(float(constraint@forced-target))
    assert equality_error < 1e-10
    # Independent parameterization: beta = particular + null_space * z.
    null = null_space(constraint.reshape(1, -1))
    particular = target*constraint/(constraint@constraint)
    z = np.linalg.lstsq(weighted@null, response-weighted@particular, rcond=None)[0]
    independent = particular+null@z
    coefficient_error = float(np.max(abs(independent-forced)))
    objective_error = abs(float(np.linalg.norm(weighted@independent-response)**2-
                                np.linalg.norm(weighted@forced-response)**2))
    assert coefficient_error < 1e-6 and objective_error < 1e-10
    return best, forced, {"rank": rank, "condition_number": float(singular[0]/singular[-1]),
                          "ordinary_stationarity_residual": normal_residual,
                          "equality_stationarity_residual": stationarity,
                          "equality_error": equality_error,
                          "independent_null_space_max_coefficient_error": coefficient_error,
                          "independent_null_space_objective_error": objective_error,
                          "all_coefficients_within_chromosome_bounds": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    start = perf_counter()
    previous = json.loads((REFERENCE / "summary.json").read_text())
    assert previous["complete"]
    path = REFERENCE / "training_examples.npz"
    dataset_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    assert dataset_hash == previous["collection"]["dataset_sha256"]
    source = np.load(WORKING_BASELINE, allow_pickle=False)
    assert np.array_equal(source, np.load(REFERENCE / "starting_candidate.npy", allow_pickle=False))
    metadata = json.loads(WORKING_BASELINE.with_suffix(".json").read_text())
    assert hashlib.sha256(WORKING_BASELINE.read_bytes()).hexdigest() == metadata["file_sha256"]
    with np.load(path, allow_pickle=False) as saved:
        features = saved["features"].astype(np.float64)
        targets = saved["targets"].astype(np.float64)
        near, groups = saved["near"].copy(), saved["case_ids"].copy()
    assert features.shape == (11192, 40) and int(near.sum()) == 752
    probe = previous["collection"]["critical_example_index"]
    assert groups[probe] == 27 and near[probe]
    design = np.column_stack([features, np.ones(len(targets))])
    common = np.load(REFERENCE / "ordinary/loss_weights.npy").astype(np.float64)
    output = args.output or PREDICTIVE_RESULTS / ("approach_fit_diagnostic_"+datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%fZ"))
    output.mkdir(parents=True, exist_ok=False)
    print("Results:", output, flush=True)
    rows, details, coefficient_arrays = [], {}, {}
    for name in ("ordinary", "near_x3"):
        weight_path = REFERENCE / name / "loss_weights.npy"
        weights = np.load(weight_path).astype(np.float64)
        assert abs(weights.sum()-1) < 1e-6
        assert np.allclose(np.bincount(groups, weights=weights, minlength=30), 1/30, atol=1e-7, rtol=0)
        best, forced, checks = solve(design, targets, weights, probe)
        best_metrics = metrics(best, design, targets, weights, common, near, probe)
        forced_metrics = metrics(forced, design, targets, weights, common, near, probe)
        adam = previous["fits"][name]
        adam_objective = adam["training_objective_raw_mse"]
        assert best_metrics["objective_raw_mse"] <= adam_objective+1e-6
        increase = forced_metrics["objective_raw_mse"]-best_metrics["objective_raw_mse"]
        assert increase >= -1e-10
        before = np.clip(design@best, -1, 1)
        after = np.clip(design@forced, -1, 1)
        mask = np.arange(len(targets)) != probe
        other = weights[mask]/weights[mask].sum()
        shift = abs(after[mask]-before[mask])*45
        affected = {"weighted_fraction_of_other_commands_changing_over_5_degrees": float(np.sum(other*(shift>5))),
                    "other_examples_mean_abs_turn_change_degrees": float(np.sum(other*shift)),
                    "other_examples_max_abs_turn_change_degrees": float(shift.max()),
                    "other_examples_command_MAE_change_degrees": forced_metrics["other_examples_turn_mae_degrees"]-best_metrics["other_examples_turn_mae_degrees"]}
        detail = {"adam_100": adam, "best_fit": best_metrics, "forced_critical_target": forced_metrics,
                  "raw_mse_reduction_from_adam_percent": 100*(adam_objective-best_metrics["objective_raw_mse"])/adam_objective,
                  "forcing_target_raw_mse_increase": increase,
                  "forcing_target_raw_mse_increase_percent": 100*increase/best_metrics["objective_raw_mse"],
                  "other_examples_effect": affected, "solver_checks": checks,
                  "weights_sha256": hashlib.sha256(weight_path.read_bytes()).hexdigest()}
        details[name] = detail
        for fit_name, values in (("best_fit", best_metrics), ("forced_target", forced_metrics)):
            rows.append({"objective": name, "fit": fit_name, **values})
        coefficient_arrays[name+"_best"] = best
        coefficient_arrays[name+"_forced"] = forced
        coefficient_arrays[name+"_weights"] = weights
        print(name, json.dumps(detail), flush=True)
    np.savez_compressed(output / "linear_fit_probes.npz", **coefficient_arrays,
                        targets=targets, case_ids=groups, critical_index=np.array(probe))
    write_csv(output / "fit_comparison.csv", rows)
    summary = {"complete": True, "dataset_sha256": dataset_hash, "source_identity": previous["source_identity"],
               "examples": len(targets), "coefficients": 41, "critical_example_index": probe,
               "critical_target_degrees": float(targets[probe]*45), "results": details,
               "numpy_version": np.__version__, "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               "note": "Offline fixed-feature raw-MSE solutions for two saved weighting schemes. Equality forces one recorded raw command to its successful target. All coefficient bounds are inactive; convexity, stationarity and independent null-space checks certify these optima. Predictions on other recorded examples can change substantially. This is not a closed-loop evaluation, an exported rover, a feasibility proof for the full steering policy, or proof that a specific hidden layer is deficient.",
               "seconds": perf_counter()-start}
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.7), layout="constrained")
    colors = ["tab:blue", "tab:orange"]
    for i, name in enumerate(("ordinary", "near_x3")):
        r = details[name]
        x = np.arange(3)+(i-.5)*.34
        axes[0].bar(x, [r["adam_100"]["training_objective_raw_mse"], r["best_fit"]["objective_raw_mse"], r["forced_critical_target"]["objective_raw_mse"]], .34, label=name, color=colors[i])
        axes[1].bar(x, [r["adam_100"]["critical_turn_degrees"], r["best_fit"]["critical_turn_degrees"], r["forced_critical_target"]["critical_turn_degrees"]], .34, color=colors[i])
        axes[2].bar(np.arange(2)+(i-.5)*.34, [r["best_fit"]["other_examples_turn_mae_degrees"],r["forced_critical_target"]["other_examples_turn_mae_degrees"]], .34, color=colors[i])
    axes[0].set(xticks=range(3), xticklabels=["Adam 100", "Best fit", "Force target"], ylabel="Own objective: weighted raw MSE", title="Fitting room and cost of enforcing the target");axes[0].legend()
    axes[1].axhline(targets[probe]*45, color="red", linestyle="--", label="Successful target")
    axes[1].set(xticks=range(3), xticklabels=["Adam 100", "Best fit", "Force target"], ylabel="Recorded approach turn (degrees)", title="One recorded movement-395 observation");axes[1].legend()
    axes[2].set(xticks=range(2), xticklabels=["Best fit", "Force target"], ylabel="Other-example command MAE (degrees)", title="Effect on the other 11,191 recorded examples")
    fig.suptitle("Fixed features: exact linear fitting probes; no rover journeys or exports")
    fig.savefig(output / "approach_fit_diagnostic.png", dpi=140);plt.close(fig)
    print("Offline diagnostic complete; no saved rover changed.", flush=True)


if __name__ == "__main__":
    main()
