"""Optimise four mask scales using differential evolution and mission fitness."""

import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path
from time import perf_counter

# Allow this script to run directly from VS Code or a Kaggle notebook.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _paths import BASELINES, MASK_RESULTS as RESULTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=44)
    parser.add_argument("--generations", type=int, default=5)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.generations < 0:
        parser.error("generations must be zero or greater")

    import numpy as np
    from morphing_udp import udp, Rover, NUMBER_OF_MODES, NUM_MODE_PARAMETERS

    start = perf_counter()
    baseline_file = BASELINES / "baseline_6_649377.npy"
    baseline = np.load(baseline_file, allow_pickle=False)
    lower, upper = map(np.asarray, udp.get_bounds())

    scale_min = 0.8
    scale_max = 1.2
    population_size = 8

    def candidate_from_scales(scales):
        """Four scale factors -> a full ESA rover candidate."""
        scales = np.asarray(scales, dtype=float)
        if scales.shape != (NUMBER_OF_MODES,):
            raise ValueError("Expected exactly four scale factors.")
        if not np.all(np.isfinite(scales)):
            raise ValueError("Scale factors must be finite.")
        if np.any(scales < scale_min) or np.any(scales > scale_max):
            raise ValueError("Scale factors must lie between 0.8 and 1.2.")

        # Always construct from the fixed baseline: scaling never accumulates.
        rover = Rover(baseline)
        for mode_index, factor in enumerate(scales):
            rover.form_masks[mode_index] *= float(factor)
        candidate = np.asarray(rover.chromosome)

        if not np.all(np.isfinite(candidate)):
            raise ValueError("Candidate contains non-finite values.")
        if np.any(candidate < lower) or np.any(candidate > upper):
            raise ValueError("Scaled masks violate the challenge bounds.")
        if not np.array_equal(
            candidate[NUM_MODE_PARAMETERS:], baseline[NUM_MODE_PARAMETERS:]
        ):
            raise ValueError("Controller parameters unexpectedly changed.")
        return candidate

    # Validate the identity mapping and scale-range endpoints without simulation.
    unchanged = candidate_from_scales(np.ones(NUMBER_OF_MODES))
    if not np.array_equal(unchanged, baseline):
        raise ValueError("Unit scales do not reconstruct the baseline exactly.")
    candidate_from_scales(np.full(NUMBER_OF_MODES, scale_min))
    candidate_from_scales(np.full(NUMBER_OF_MODES, scale_max))
    print("Setup OK: unit scales preserve baseline; range endpoints are valid.", flush=True)
    if args.check_only:
        return

    import scipy
    from scipy.optimize import differential_evolution

    # Kaggle's input folder is read-only, so write results to its working folder.
    default_root = (
        Path("/kaggle/working/rover_results")
        if Path("/kaggle/working").is_dir()
        else RESULTS
    )
    output = args.output or default_root / f"mask_scales_de_seed_{args.seed}"
    output = output.resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("Output folder already has results. Choose a new --output folder.")
    output.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    population = rng.uniform(
        scale_min, scale_max, size=(population_size, NUMBER_OF_MODES)
    )
    population[0] = 1.0  # Include the unchanged design among initial proposals.

    config = {
        "method": "differential_evolution",
        "parameterisation": "four mask scales; controller fixed",
        "seed": args.seed,
        "scale_bounds": [scale_min, scale_max],
        "population_size": population_size,
        "max_generations": args.generations,
        "maximum_evaluations": population_size * (args.generations + 1),
        "baseline_sha256": hashlib.sha256(baseline_file.read_bytes()).hexdigest(),
        "simulator_sha256": hashlib.sha256(
            (BASELINES.parent / "morphing_udp.py").read_bytes()
        ).hexdigest(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
    }
    (output / "settings.json").write_text(json.dumps(config, indent=2))

    evaluations = 0
    best_score = float("inf")
    best_scales = None
    baseline_score = None
    log_file = output / "evaluations.csv"
    with log_file.open("w", newline="") as stream:
        csv.writer(stream).writerow([
            "evaluation", "scale0", "scale1", "scale2", "scale3",
            "fitness", "best_fitness", "improved_best", "seconds",
        ])

    def evaluate(scales):
        """The scalar objective passed to SciPy: lower fitness is better."""
        nonlocal evaluations, best_score, best_scales, baseline_score
        candidate = candidate_from_scales(scales)
        evaluations += 1
        evaluation_start = perf_counter()
        print(f"\nEvaluation {evaluations}: scales {np.round(scales, 6)}", flush=True)
        score = float(udp.fitness(candidate)[0])
        if not np.isfinite(score):
            raise ValueError("Simulator returned a non-finite fitness.")
        if np.array_equal(scales, np.ones(NUMBER_OF_MODES)):
            baseline_score = score
        improved = score < best_score
        if improved:
            best_score = score
            best_scales = np.asarray(scales).copy()
            # Save the candidate, score, and scales together after improvements.
            temporary = output / "best.tmp"
            with temporary.open("wb") as stream:
                np.savez_compressed(
                    stream, candidate=candidate, fitness=score, scales=best_scales
                )
            os.replace(temporary, output / "best.npz")
            np.save(output / "best_candidate.npy", candidate)

        with log_file.open("a", newline="") as stream:
            csv.writer(stream).writerow([
                evaluations, *map(float, scales), score, best_score,
                improved, perf_counter() - evaluation_start,
            ])
        print(f"Fitness: {score:.9f} | best: {best_score:.9f}", flush=True)
        return score

    # Providing an explicit population fixes its actual size at eight members.
    # Disabling polish avoids unbudgeted local gradient-based refinement.
    result = differential_evolution(
        evaluate,
        bounds=[(scale_min, scale_max)] * NUMBER_OF_MODES,
        init=population,
        maxiter=args.generations,
        strategy="best1bin",
        mutation=(0.5, 1.0),
        recombination=0.7,
        rng=rng,
        polish=False,
        workers=1,
        updating="immediate",
    )

    summary = {
        "baseline_fitness": baseline_score,
        "best_fitness": best_score,
        "best_scales": best_scales.tolist(),
        "evaluations": evaluations,
        "generations_completed": int(result.nit),
        "termination_reason": str(result.message),
        "minutes": (perf_counter() - start) / 60,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\nFinished:\n" + json.dumps(summary, indent=2), flush=True)
    print("Results:", output, flush=True)
    if sys.platform == "win32":
        import winsound
        winsound.MessageBeep()


if __name__ == "__main__":
    main()