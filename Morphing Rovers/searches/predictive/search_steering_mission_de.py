"""Bounded DE search selecting steering changes by complete mission fitness.

Search eight calibrated directions in the 41 steering-output parameters.
The directions use observed features, never teacher targets. All proposals drive
all 30 scenarios; there is no imitation loss, physics gradient or teacher hook.
At most 32 objective calls, 34 distinct candidates including three references,
and two extra winner confirmations. Old references are never overwritten.
"""

import argparse
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

SEARCHES = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SEARCHES), str(SEARCHES / "masks"), str(SEARCHES / "predictive"), str(SEARCHES / "diagnostics")]
from _paths import ROOT, WORKING_BASELINE, PREDICTIVE_RESULTS
from compare_all_mask_blends import fingerprint, read_scores, run_checkpointed
from test_merged_sigmoid_scales import verify_routes
from morphing_udp import Rover, udp

DATA = PREDICTIVE_RESULTS / "approach_weighting_20261112_155222_045021Z"
FITNESS_REFERENCE = ROOT / "results/masks/mask_coverage_20261106_133215_245804Z/best_network_candidate.npy"
COLLECTION_REFERENCE = PREDICTIVE_RESULTS / "merged_sigmoid_scales_20261111_172834_700308Z/best_collection_candidate.npy"
POPULATION, GENERATIONS, DIMENSIONS, AMPLITUDE = 8, 3, 8, .02
REFERENCES = ("working_candidate", "fitness_reference", "collection_reference")


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def npy_bytes(values):
    stream = io.BytesIO()
    np.save(stream, values, allow_pickle=False)
    return stream.getvalue()


def source_beta(candidate):
    controller = Rover(candidate.copy()).Control
    return np.r_[controller.output.weight[1].numpy(), controller.output.bias[1].numpy()].astype(np.float64)


def candidate_from_coordinates(source, directions, coordinates):
    coordinates = np.asarray(coordinates, dtype=np.float64)
    assert coordinates.shape == (DIMENSIONS,) and np.isfinite(coordinates).all()
    assert np.max(abs(coordinates)) <= 1+1e-12
    beta = source_beta(source)+coordinates@directions
    rover, before = Rover(source.copy()), Rover(source.copy())
    with torch.no_grad():
        rover.Control.output.weight[1].copy_(torch.tensor(beta[:40], dtype=torch.float32))
        rover.Control.output.bias[1].copy_(torch.tensor(beta[40], dtype=torch.float32))
    old = dict(before.Control.named_parameters())
    for name, value in rover.Control.named_parameters():
        if name in ("output.weight", "output.bias"):
            assert torch.equal(value[0], old[name][0])
        else:
            assert torch.equal(value, old[name]), name
    result = np.asarray(rover.chromosome).copy()
    assert np.array_equal(result[:484], source[:484]) and np.array_equal(result[-7:], source[-7:])
    lower, upper = map(np.asarray, udp.get_bounds())
    assert np.isfinite(result).all() and np.all(result >= lower) and np.all(result <= upper)
    assert np.array_equal(result, np.asarray(Rover(result.copy()).chromosome))
    return result


def make_package(destination):
    """Write a self-contained Kaggle snapshot directly into a ZIP."""
    if destination.exists():
        raise FileExistsError(f"Choose a new package name; existing snapshot preserved: {destination}")
    previous = json.loads((DATA / "summary.json").read_text())
    dataset_hash = hashlib.sha256((DATA / "training_examples.npz").read_bytes()).hexdigest()
    assert previous["complete"] and dataset_hash == previous["collection"]["dataset_sha256"]
    source = np.load(WORKING_BASELINE, allow_pickle=False)
    assert fingerprint(source) == previous["source_identity"]["candidate_fingerprint"]
    with np.load(DATA / "training_examples.npz", allow_pickle=False) as saved:
        features = saved["features"].astype(np.float64)
        cases = saved["case_ids"].copy()
    counts = np.bincount(cases, minlength=30)
    weights = 1/(30*counts[cases])
    mean = np.sum(features*weights[:, None], axis=0)
    centered = features-mean
    _, singular, vt = np.linalg.svd(centered*np.sqrt(weights[:, None]), full_matrices=False)
    assert np.min(singular[:DIMENSIONS-1]) > 1e-6
    directions = np.zeros((DIMENSIONS, 41), dtype=np.float64)
    directions[0, 40] = AMPLITUDE
    directions[1:, :40] = AMPLITUDE*vt[:DIMENSIONS-1]/singular[:DIMENSIONS-1, None]
    directions[1:, 40] = -directions[1:, :40]@mean
    # Each coordinate has a comparable RMS effect on recorded raw commands.
    changes = np.column_stack([features, np.ones(len(features))])@directions.T
    gram = changes.T@(weights[:, None]*changes)
    assert np.allclose(gram, AMPLITUDE**2*np.eye(DIMENSIONS), atol=1e-10, rtol=1e-8)
    beta = source_beta(source)
    radius = np.sum(abs(directions), axis=0)
    assert np.all(beta-radius >= -100) and np.all(beta+radius <= 100)
    assert np.array_equal(candidate_from_coordinates(source, directions, np.zeros(DIMENSIONS)), source)
    payload = {}
    for path in [ROOT / "morphing_udp.py", *sorted((ROOT / "data").rglob("*")), *sorted(SEARCHES.rglob("*.py"))]:
        if path.is_file():
            payload[path.relative_to(ROOT).as_posix()] = path.read_bytes()
    for name, path in zip(REFERENCES, (WORKING_BASELINE, FITNESS_REFERENCE, COLLECTION_REFERENCE)):
        payload[f"mission_steering_inputs/{name}.npy"] = path.read_bytes()
    payload["mission_steering_inputs/directions.npy"] = npy_bytes(directions)
    info = {"schema": 1, "methods": "Differential evolution of calibrated steering directions using actual mean mission fitness",
            "source_dataset_sha256": dataset_hash, "basis_uses_teacher_targets": False,
            "examples": len(features), "dimensions": DIMENSIONS, "population": POPULATION,
            "generations": GENERATIONS, "per_direction_recorded_raw_command_rms": AMPLITUDE,
            "direction_gram_max_error": float(np.max(abs(gram-AMPLITUDE**2*np.eye(DIMENSIONS)))),
            "max_abs_coefficient_over_whole_search_box": float(np.max(abs(beta)+radius)),
            "reference_fingerprints": {name: fingerprint(np.load(path, allow_pickle=False)) for name, path in zip(REFERENCES, (WORKING_BASELINE, FITNESS_REFERENCE, COLLECTION_REFERENCE))}}
    payload["mission_steering_inputs/inputs.json"] = json.dumps(info, indent=2).encode()
    manifest = {name: hashlib.sha256(content).hexdigest() for name, content in payload.items()}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in payload.items():
            archive.writestr(name, content)
        archive.writestr("package_manifest.json", json.dumps(manifest, indent=2))
    with zipfile.ZipFile(destination) as archive:
        assert archive.testzip() is None
    print(json.dumps(info, indent=2), flush=True)
    print("Prepared and verified:", destination, flush=True)


def run(args):
    import scipy
    from scipy.optimize import differential_evolution
    assert tuple(map(int, scipy.__version__.split(".")[:2])) >= (1, 15)
    bundle = args.bundle.resolve()
    info = json.loads((bundle / "inputs.json").read_text())
    designs = {name: np.load(bundle / f"{name}.npy", allow_pickle=False) for name in REFERENCES}
    assert all(fingerprint(candidate) == info["reference_fingerprints"][name] for name, candidate in designs.items())
    source, directions = designs["working_candidate"], np.load(bundle / "directions.npy", allow_pickle=False)
    assert directions.shape == (DIMENSIONS, 41) and np.isfinite(directions).all()
    beta = source_beta(source)
    radius = np.sum(abs(directions), axis=0)
    assert np.all(abs(beta)+radius <= 100)
    assert np.array_equal(candidate_from_coordinates(source, directions, np.zeros(DIMENSIONS)), source)
    for coordinate in np.r_[np.eye(DIMENSIONS), -np.eye(DIMENSIONS)]:
        candidate_from_coordinates(source, directions, coordinate)
    print("Setup OK: zero reconstructs working rover; full search box is in bounds; steering-only exports pass.", flush=True)
    if args.check_only:
        return
    started = perf_counter()
    output = args.resume or args.output or PREDICTIVE_RESULTS / f"steering_mission_de_seed_{args.seed}"
    settings = {"seed": args.seed, "population": POPULATION, "generations": GENERATIONS,
                "dimensions": DIMENSIONS, "maximum_objective_calls": POPULATION*(GENERATIONS+1),
                "maximum_distinct_search_and_reference_candidates": 34, "maximum_full_evaluations_with_confirmations": 36,
                "inputs_sha256": hashlib.sha256((bundle / "inputs.json").read_bytes()).hexdigest(),
                "directions_sha256": hashlib.sha256((bundle / "directions.npy").read_bytes()).hexdigest(),
                "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "simulator_sha256": hashlib.sha256((ROOT / "morphing_udp.py").read_bytes()).hexdigest(),
                "torch_version": str(torch.__version__), "numpy_version": np.__version__, "scipy_version": scipy.__version__,
                "objective": "mean official fitness across all 30 scenarios; no imitation loss or teacher override",
                "parameter_scope": "8 search coordinates changing only 40 steering weights and one bias"}
    if args.resume:
        assert json.loads((output / "settings.json").read_text()) == settings, "Snapshot/environment differs; use a new output directory"
    else:
        output.mkdir(parents=True, exist_ok=False)
        save_json(output / "settings.json", settings)
    print("Results:", output, flush=True)
    cases = [(m, s) for m in range(6) for s in range(5)]
    evaluated, requests = {}, []
    def run_nn(rover, m, s, record, unused):
        with torch.no_grad():
            return udp.run_single_scenario(rover, m, s, record)
    def evaluate(candidate, label):
        key = fingerprint(candidate)
        if key in evaluated:
            return evaluated[key]
        assert len(evaluated) < 34, "Distinct-candidate budget exceeded"
        folder = output / "candidates" / key[:16]
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "candidate.npy"
        if path.exists():
            assert np.array_equal(np.load(path, allow_pickle=False), candidate)
        else:
            np.save(path, candidate)
        candidate = np.load(path, allow_pickle=False)
        print(f"Evaluating {label} | candidate {len(evaluated)+1}/34", flush=True)
        rows = run_checkpointed(candidate, folder, cases, scenario_runner=run_nn, result_prefix="network")
        check = verify_routes(rows, folder / "network_routes.json")
        result = {"candidate_fingerprint": key, "fitness": float(np.mean([r["fitness"] for r in rows])),
                  "collected": int(sum(r["collected"] for r in rows)), "folder": str(folder.relative_to(output)),
                  "label": label, "route_verification": check}
        save_json(folder / "evaluation.json", result)
        evaluated[key] = result
        save_json(output / "evaluations.json", list(evaluated.values()))
        print(f"Fitness {result['fitness']:.9f} | collected {result['collected']}/30", flush=True)
        return result
    references = {name: evaluate(candidate, name) for name, candidate in designs.items()}
    rng = np.random.default_rng(args.seed)
    population = rng.uniform(-.25, .25, size=(POPULATION, DIMENSIONS))
    population[0] = 0.
    def objective(coordinates):
        assert len(requests) < POPULATION*(GENERATIONS+1)
        candidate = candidate_from_coordinates(source, directions, coordinates)
        result = evaluate(candidate, f"DE objective call {len(requests)+1}")
        requests.append({"call": len(requests)+1, "coordinates": coordinates.tolist(), **result})
        save_json(output / "objective_calls.json", requests)
        return result["fitness"]
    solution = differential_evolution(objective, bounds=[(-1., 1.)]*DIMENSIONS, init=population,
                                     maxiter=GENERATIONS, rng=rng, strategy="best1bin", mutation=(.5, 1.),
                                     recombination=.7, polish=False, tol=0., atol=0., workers=1, updating="immediate")
    winner = min(evaluated.values(), key=lambda r: r["fitness"])
    collection_winner = max(evaluated.values(), key=lambda r: (r["collected"], -r["fitness"]))
    reference_keys = {r["candidate_fingerprint"] for r in references.values()}
    confirmed = {}
    for choice, row in (("fitness", winner), ("collection", collection_winner)):
        key = row["candidate_fingerprint"]
        candidate = np.load(output / row["folder"] / "candidate.npy", allow_pickle=False)
        if key not in reference_keys and key not in confirmed:
            folder = output / "confirmations" / key[:16]
            folder.mkdir(parents=True, exist_ok=True)
            print("Confirming new winner in a second full saved-candidate evaluation...", flush=True)
            rows = run_checkpointed(candidate, folder, cases, scenario_runner=run_nn, result_prefix="network")
            assert abs(float(np.mean([r["fitness"] for r in rows]))-row["fitness"]) < 1e-7
            assert sum(r["collected"] for r in rows) == row["collected"]
            confirmed[key] = verify_routes(rows, folder / "network_routes.json")
        np.save(output / ("best_candidate.npy" if choice == "fitness" else "best_collection_candidate.npy"), candidate)
    summary = {"complete": True, "settings": settings, "references": references, "fitness_winner": winner,
               "collection_winner": collection_winner, "objective_calls": len(requests),
               "distinct_search_and_reference_candidates": len(evaluated), "confirmed_new_winners": confirmed,
               "generations_completed": int(solution.nit), "termination": str(solution.message),
               "minutes_this_invocation": (perf_counter()-started)/60,
               "note": "Direct mission-fitness search in eight directions, not all 41 degrees of freedom. PCA directions use source observations but no teacher labels. Every reference and trial is evaluated in the current environment. All scenarios are known optimization cases; no held-out claim. Resume deterministically replays DE and reuses completed candidate/case checkpoints, rather than restoring SciPy internal state."}
    save_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    if sys.platform == "win32":
        import winsound
        winsound.MessageBeep()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--make-package", type=Path)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--seed", type=int, default=44)
    args = parser.parse_args()
    if args.output and args.resume:
        parser.error("Use --output or --resume")
    torch.set_num_threads(1)
    if args.make_package:
        make_package(args.make_package.resolve())
    elif args.bundle:
        run(args)
    else:
        parser.error("Use --make-package ZIP or --bundle INPUT_FOLDER")


if __name__ == "__main__":
    main()
