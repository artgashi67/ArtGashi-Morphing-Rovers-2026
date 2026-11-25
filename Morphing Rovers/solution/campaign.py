"""Search native rover missions with resumable Differential Evolution.

Eleven bounded coordinates change four form scales, four terrain blends,
steering gain/bias and the threshold for requesting a form change. Every
objective value comes from all 30 official simulator missions. There is no
teacher replacement, gradient through the simulator or frozen-route score.

Local work stops after four minutes by default. Longer work requires the
explicit --cloud option, intended for the packaged Kaggle notebook.
"""

import argparse
import hashlib
import importlib.metadata
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from solution.controller import validate_candidate
from solution.evaluation import Budget, BudgetExpired, evaluate, fingerprint, save_json
from morphing_udp import Rover, udp


DIMENSIONS = 11
UNIT_POINT = np.r_[np.full(4, .5), np.zeros(4), .5, .5, 0.]
DEFAULT_SOURCE = ROOT / "solution/artifacts/best_candidate.npy"
DEFAULT_PROTOTYPES = ROOT / "solution/inputs/prototypes.npy"
DEFAULT_OUTPUT = ROOT / "outputs/joint_mission_de"
# The two current deadline failures run first, but every proposal still runs
# every case. Their order does not change the mean official fitness.
CASES = [(1, 0), (2, 2)] + [
    (m, s) for m in range(6) for s in range(5) if (m, s) not in {(1, 0), (2, 2)}
]


class CloudBudget:
    """Permit a longer remote deadline without weakening the local Budget."""

    def __init__(self, seconds):
        self.started = perf_counter()
        self.seconds = float(seconds)
        if not np.isfinite(self.seconds) or self.seconds <= 0:
            raise ValueError("Cloud budget must be a positive finite number.")

    def check(self):
        if self.elapsed >= self.seconds:
            raise BudgetExpired("Cloud runtime budget reached; checkpoints are ready to resume.")

    @property
    def elapsed(self):
        return perf_counter() - self.started


def file_sha256(path):
    """Identify exact input and source-code bytes before using a checkpoint."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def resolve_input(path):
    """Interpret relative input names from the project root, not the terminal."""
    path = Path(path)
    return (path if path.is_absolute() else ROOT / path).resolve()


def load_inputs(source_path, prototypes_path):
    """Load an identified native source and four positive-centred prototypes."""
    source = validate_candidate(np.load(source_path, allow_pickle=False))
    metadata_path = source_path.with_suffix(".json")
    metadata = read_json(metadata_path)
    if metadata.get("candidate_fingerprint") != fingerprint(source):
        raise ValueError("Source fingerprint does not match its adjacent JSON record.")
    if metadata.get("file_sha256") != file_sha256(source_path):
        raise ValueError("Source file SHA256 does not match its adjacent JSON record.")
    prototypes = np.asarray(np.load(prototypes_path, allow_pickle=False), dtype=np.float64)
    if prototypes.shape == (4, 11, 11):
        prototypes = prototypes.reshape(4, 121)
    if prototypes.shape != (4, 121) or not np.isfinite(prototypes).all():
        raise ValueError("Expected four finite 11 by 11 terrain prototypes.")
    if np.any(prototypes[:, 60] <= 0):
        raise ValueError("Every prototype centre must be positive.")
    # Any blend is between its endpoints; at most double their magnitudes.
    if 2 * max(abs(source[:484]).max(), abs(prototypes).max()) > 100:
        raise ValueError("The proposed scale/blend box could violate official mask bounds.")
    controller = Rover(source.copy()).Control
    steering_weight = controller.output.weight[1].detach().numpy()
    steering_bias = float(controller.output.bias[1])
    mode_bias = float(controller.output.bias[0])
    if np.max(abs(steering_weight)) * 1.5 > 100 or abs(steering_bias) * 1.5 + .15 > 100:
        raise ValueError("The steering search box could violate official parameter bounds.")
    if mode_bias - 16 < -100 or mode_bias > 100:
        raise ValueError("The morph threshold box could violate official parameter bounds.")
    return source, prototypes


def make_candidate(source, prototypes, point):
    """Translate eleven search coordinates into a valid saved native rover.

    Coordinates 0:4 give log scales 0.5..2. Coordinates 4:8 blend the forms
    toward prototypes. Coordinates 8 and 9 give steering gain 0.5..1.5 and
    bias -0.15..0.15. Coordinate 10 subtracts 0..16 from a learned morph bias.
    A constant morph output keeps its original policy: a threshold cannot
    learn when to switch if it has no state-dependent input. This leaves ten
    effective coordinates for the feedback source and eleven for the learned NN.
    All other network parameters and the architecture remain unchanged.
    """
    point = np.asarray(point, dtype=np.float64)
    if point.shape != (DIMENSIONS,) or not np.isfinite(point).all() or np.any((point < 0) | (point > 1)):
        raise ValueError("Expected eleven finite normalized coordinates in [0,1].")
    scales = 2. ** (2 * point[:4] - 1)
    blends = point[4:8, None]
    forms = scales[:, None] * ((1 - blends) * source[:484].reshape(4, 121) + blends * prototypes)
    rover = Rover(source.copy())
    before = {name: value.detach().clone() for name, value in rover.Control.named_parameters()}
    gain, bias, threshold = .5 + point[8], .3 * (point[9] - .5), 16 * point[10]
    with torch.no_grad():
        rover.form_masks.copy_(torch.tensor(forms.reshape(4, 11, 11), dtype=torch.float32))
        rover.Control.output.weight[1].mul_(float(gain))
        rover.Control.output.bias[1].mul_(float(gain)).add_(float(bias))
        if torch.count_nonzero(rover.Control.output.weight[0]).item():
            rover.Control.output.bias[0].sub_(float(threshold))
    result = validate_candidate(np.asarray(rover.chromosome))
    assert np.array_equal(result[-7:], source[-7:]), "Architecture choices changed."
    for name, value in rover.Control.named_parameters():
        if name == "output.weight":
            assert torch.equal(value[0], before[name][0]), "Morph output weights changed."
        elif name not in {"output.bias"}:
            assert torch.equal(value, before[name]), f"Unexpected change to {name}."
    return result


def mutate_and_cross(population, parent_index, rng, mutation=.8, crossover=.7):
    """DE/rand/1/bin: three distinct donors, clipped repair, forced crossover."""
    choices = np.delete(np.arange(len(population)), parent_index)
    a, b, c = rng.choice(choices, 3, replace=False)
    mutant = np.clip(population[a] + mutation * (population[b] - population[c]), 0., 1.)
    take_mutant = rng.random(DIMENSIONS) < crossover
    take_mutant[int(rng.integers(DIMENSIONS))] = True
    return np.where(take_mutant, mutant, population[parent_index])


def initial_population(size, rng):
    """Keep the exact source and mix nearby proposals with broad exploration."""
    population = rng.random((size, DIMENSIONS))
    nearby = max(1, size // 2)
    population[:nearby] = np.clip(UNIT_POINT + rng.normal(0., .10, (nearby, DIMENSIONS)), 0., 1.)
    population[0] = UNIT_POINT
    return population


def rank(result):
    """Collecting more samples takes priority over lowering mean fitness."""
    return (-int(result["collected"]), float(result["fitness"]))


def identity_for(args, source_path, prototypes_path, source):
    """Guard reuse by inputs, actual runtime and all simulator/evaluator code."""
    code = [Path(__file__), ROOT / "solution/controller.py", ROOT / "solution/evaluation.py", ROOT / "morphing_udp.py"]
    target_path = ROOT / "docs/project_target.json"
    return {
        "schema": 1,
        "algorithm": "DE/rand/1/bin; deferred replacement; clipping repair",
        "population": args.population, "generations": args.generations,
        "seed": args.seed, "mutation": args.mutation, "crossover": args.crossover,
        "dimensions": DIMENSIONS, "rank": ["negative collected count", "mean official fitness"],
        "source_fingerprint": fingerprint(source), "source_sha256": file_sha256(source_path),
        "source_record_sha256": file_sha256(source_path.with_suffix(".json")),
        "prototypes_sha256": file_sha256(prototypes_path),
        "code_sha256": {p.relative_to(ROOT).as_posix(): file_sha256(p) for p in code},
        "target_sha256": file_sha256(target_path),
        "data_sha256": {p.relative_to(ROOT).as_posix(): file_sha256(p)
                        for p in sorted((ROOT / "data").rglob("*")) if p.is_file()},
        "torch_version": str(torch.__version__), "numpy_version": np.__version__,
        "torchvision_version": importlib.metadata.version("torchvision"),
        "python_version": list(sys.version_info[:3]),
        "cases": [list(p) for p in CASES], "teacher_override": False,
        "parameter_scope": "four mask scales, four blends, steering gain/bias; morph threshold only for state-dependent mode output",
    }


def check_setup(source, prototypes):
    """Check exports and search mechanics without running simulator journeys."""
    rng = np.random.default_rng(1927)
    points = [UNIT_POINT, np.zeros(DIMENSIONS), np.ones(DIMENSIONS)]
    for dimension in range(DIMENSIONS):
        for endpoint in (0., 1.):
            point = UNIT_POINT.copy()
            point[dimension] = endpoint
            points.append(point)
    points.extend(rng.random((128, DIMENSIONS)))
    for point in points:
        make_candidate(source, prototypes, point)
    assert np.array_equal(make_candidate(source, prototypes, UNIT_POINT), source), "Unit coordinates must preserve the source exactly."
    population = initial_population(6, rng)
    for i in range(len(population)):
        trial = mutate_and_cross(population, i, rng)
        assert trial.shape == (DIMENSIONS,) and np.all((trial >= 0) & (trial <= 1))
    return {"native_unit_export_exact": True, "valid_export_checks": len(points),
            "search_box_bounds_checked_analytically": True, "bounded_DE_operators_checked": True,
            "native_missions_run": 0}


def compact_result(result, point, output):
    """Keep enough data for selection while detailed cases stay in their folder."""
    folder = Path(result["folder"])
    return {"candidate_fingerprint": result["candidate_fingerprint"],
            "collected": int(result["collected"]), "fitness": float(result["fitness"]),
            "point": np.asarray(point).tolist(), "folder": folder.relative_to(output).as_posix()}


def target_reached(result, target):
    return (int(result["collected"]) == int(target["required_collected_samples"])
            and float(result["fitness"]) <= float(target["maximum_mean_fitness"]))


def selected_results(state):
    """Keep a collection-first leader and a separately labelled fitness leader."""
    values = list(state["evaluated"].values())
    if not values:
        return {}
    return {"collection": min(values, key=rank), "fitness": min(values, key=lambda r: r["fitness"])}


def write_status(output, state, budget, status, target, message=None):
    """Make progress and the current best visible after interruption or completion."""
    leaders = selected_results(state)
    summary = {"status": status, "complete": state["phase"] == "done", "target": target,
               "target_met": bool(state.get("public_fitness_verified")),
               "generation": state["generation"], "target_index": state["index"],
               "objective_calls_completed": state["calls"],
               "distinct_native_candidates": len(state["evaluated"]),
               "leaders": leaders, "independent_confirmations": state["confirmations"],
               "public_fitness": state.get("public_fitness"),
               "seconds_this_invocation": budget.elapsed,
               "resume": "Run the same inputs/settings with --resume pointing to this folder.",
               "note": "Every rank uses all 30 actual native cases. All cases are known optimization cases; there is no held-out performance claim."}
    if message:
        summary["message"] = message
    for role, result in leaders.items():
        candidate = np.load(output / result["folder"] / "candidate.npy", allow_pickle=False)
        np.save(output / f"best_{role}_candidate.npy", candidate)
    save_json(output / "summary.json", summary)
    return summary


def evaluate_point(point, state, source, prototypes, output, budget):
    """Reuse a fully measured candidate or finish its missing native cases."""
    candidate = make_candidate(source, prototypes, point)
    key = fingerprint(candidate)
    if key not in state["evaluated"]:
        print(f"Evaluating candidate {len(state['evaluated'])+1} | all 30 native missions", flush=True)
        result = evaluate(candidate, output / "candidates" / key, CASES, budget)
        state["evaluated"][key] = compact_result(result, point, output)
        print(f"Collected {result['collected']}/30 | fitness {result['fitness']:.9f}", flush=True)
    return state["evaluated"][key]


def public_fitness(candidate, budget):
    """Verify the target through udp.fitness with the same per-step deadline."""
    budget.check()
    handle = torch.nn.modules.module.register_module_forward_pre_hook(lambda *_: budget.check())
    try:
        with torch.no_grad():
            value = float(udp.fitness(candidate)[0])
    finally:
        handle.remove()
    budget.check()
    return value


def run_campaign(args, source, prototypes, identity, output, budget):
    """Advance or exactly resume DE, including a partially evaluated trial.

    Before a trial runs, save its coordinates and the generator state after
    sampling them. If time expires, that same trial resumes without drawing
    different random numbers. After every complete trial, commit selection
    and the next index. Generation replacement is deferred until all parents
    have been tested against the same old population.
    """
    checkpoint = output / "algorithm_state.json"
    if args.resume:
        if read_json(output / "identity.json") != identity:
            raise ValueError("Resume input/runtime/code identity differs. Use a new output folder.")
        state = read_json(checkpoint)
        rng = np.random.default_rng()
        rng.bit_generator.state = state["rng_state"]
    else:
        output.mkdir(parents=True, exist_ok=False)
        save_json(output / "identity.json", identity)
        (output / "runner_snapshot.py").write_bytes(Path(__file__).read_bytes())
        rng = np.random.default_rng(args.seed)
        state = {"phase": "initial", "generation": 0, "index": 0, "calls": 0,
                 "population": initial_population(args.population, rng).tolist(),
                 "scores": [None] * args.population, "next_population": None, "next_scores": None,
                 "pending": None, "rng_state": rng.bit_generator.state, "evaluated": {},
                 "confirmations": {}, "public_fitness": None, "public_fitness_verified": False}
        save_json(checkpoint, state)
    target = read_json(ROOT / "docs/project_target.json")
    print("Results:", output, flush=True)
    print("Target: 30/30 and mean fitness <=", target["maximum_mean_fitness"], flush=True)
    try:
        while state["phase"] in {"initial", "de"}:
            budget.check()
            if state["phase"] == "initial":
                index = state["index"]
                if state["pending"] is None:
                    state["pending"] = state["population"][index]
                    save_json(checkpoint, state)
                result = evaluate_point(state["pending"], state, source, prototypes, output, budget)
                state["scores"][index] = list(rank(result))
                state["index"] += 1
                state["calls"] += 1
                state["pending"] = None
                if state["index"] == args.population:
                    state["phase"] = "de" if args.generations else "confirm"
                    state["index"] = 0
            else:
                if state["generation"] >= args.generations:
                    state["phase"] = "confirm"
                    save_json(checkpoint, state)
                    break
                if state["next_population"] is None:
                    state["next_population"] = [p.copy() for p in state["population"]]
                    state["next_scores"] = [s.copy() for s in state["scores"]]
                index = state["index"]
                if state["pending"] is None:
                    point = mutate_and_cross(np.asarray(state["population"]), index, rng, args.mutation, args.crossover)
                    state["pending"] = point.tolist()
                    state["rng_state"] = rng.bit_generator.state
                    save_json(checkpoint, state)
                result = evaluate_point(state["pending"], state, source, prototypes, output, budget)
                if rank(result) < tuple(state["scores"][index]):
                    state["next_population"][index] = state["pending"]
                    state["next_scores"][index] = list(rank(result))
                state["index"] += 1
                state["calls"] += 1
                state["pending"] = None
                if state["index"] == args.population:
                    state["population"] = state["next_population"]
                    state["scores"] = state["next_scores"]
                    state["next_population"] = state["next_scores"] = None
                    state["index"] = 0
                    state["generation"] += 1
                    print(f"Completed generation {state['generation']}/{args.generations}", flush=True)
                    if state["generation"] >= args.generations:
                        state["phase"] = "confirm"
            # Reaching the target stops new proposals, then starts independent
            # confirmation. A promising single run never counts as completion.
            if target_reached(result, target):
                state["phase"] = "confirm"
            state["rng_state"] = rng.bit_generator.state
            save_json(checkpoint, state)
            write_status(output, state, budget, "running", target)

        if state["phase"] == "confirm":
            source_result = state["evaluated"][fingerprint(source)]
            for role, result in selected_results(state).items():
                improved = rank(result) < rank(source_result) if role == "collection" else result["fitness"] < source_result["fitness"]
                key = result["candidate_fingerprint"]
                if (not improved and not target_reached(result, target)) or key in state["confirmations"]:
                    continue
                print(f"Confirming saved {role} leader independently...", flush=True)
                candidate = np.load(output / result["folder"] / "candidate.npy", allow_pickle=False)
                confirmation = evaluate(candidate, output / "confirmations" / key, CASES, budget)
                first = read_json(output / result["folder"] / "summary.json")
                assert first["scores"] == confirmation["scores"], "Independent scenario scores changed."
                for m, s in CASES:
                    filename = f"case_{m}_{s}.json"
                    assert read_json(output / result["folder"] / filename) == read_json(output / "confirmations" / key / filename), "Independent routes changed."
                state["confirmations"][key] = {"collected": confirmation["collected"],
                                                "fitness": confirmation["fitness"], "exact_scores_and_routes": True,
                                                "folder": (Path("confirmations") / key).as_posix()}
                save_json(checkpoint, state)
            winner = selected_results(state)["collection"]
            if target_reached(winner, target) and not state["public_fitness_verified"]:
                assert winner["candidate_fingerprint"] in state["confirmations"] or fingerprint(source) == winner["candidate_fingerprint"]
                candidate = np.load(output / winner["folder"] / "candidate.npy", allow_pickle=False)
                value = public_fitness(candidate, budget)
                assert abs(value - winner["fitness"]) < 2e-5 and value <= target["maximum_mean_fitness"]
                state["public_fitness"] = value
                state["public_fitness_verified"] = True
            state["phase"] = "done"
            save_json(checkpoint, state)
        result = write_status(output, state, budget, "completed", target)
        print(f"Finished | target verified: {result['target_met']}", flush=True)
        return result
    except BudgetExpired as error:
        state["rng_state"] = rng.bit_generator.state
        save_json(checkpoint, state)
        result = write_status(output, state, budget, "budget_reached", target, str(error))
        print(str(error), flush=True)
        print("Progress saved. Resume this folder to continue the same trial.", flush=True)
        return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--prototypes", type=Path, default=DEFAULT_PROTOTYPES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--population", type=int, default=12)
    parser.add_argument("--generations", type=int, default=12)
    parser.add_argument("--seed", type=int, default=44)
    parser.add_argument("--mutation", type=float, default=.8)
    parser.add_argument("--crossover", type=float, default=.7)
    parser.add_argument("--budget-seconds", type=float, default=240.)
    parser.add_argument("--cloud", action="store_true", help="Explicitly allow a budget longer than the local cap; intended for Kaggle.")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args(argv)
    if args.population < 6 or args.generations < 0:
        parser.error("Use population >= 6 and generations >= 0.")
    if not 0 < args.mutation <= 2 or not 0 <= args.crossover <= 1:
        parser.error("Use mutation in (0,2] and crossover in [0,1].")
    if not np.isfinite(args.budget_seconds) or args.budget_seconds <= 0:
        parser.error("Budget must be a positive finite number.")
    if not args.cloud and args.budget_seconds > 1100:
        parser.error("Local runs are capped at 1100 seconds. Prepare Kaggle and use --cloud for longer work.")
    torch.set_num_threads(1)
    source_path, prototypes_path = resolve_input(args.source), resolve_input(args.prototypes)
    source, prototypes = load_inputs(source_path, prototypes_path)
    identity = identity_for(args, source_path, prototypes_path, source)
    if args.check_only:
        print(json.dumps(check_setup(source, prototypes), indent=2), flush=True)
        return
    output = resolve_input(args.resume or args.output)
    budget = CloudBudget(args.budget_seconds) if args.cloud else Budget(args.budget_seconds)
    run_campaign(args, source, prototypes, identity, output, budget)


if __name__ == "__main__":
    main()
