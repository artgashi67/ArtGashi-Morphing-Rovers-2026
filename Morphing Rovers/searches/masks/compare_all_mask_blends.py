"""Test small blends on every mask, then aggressive blends, reusing full runs.

Default amounts: 2%, 5%, 10%, then 25%, 50%, 100%. The original candidate and
step-34 patch stay fixed. A patch-matching score is not a completed mission run.
"""

import argparse
import csv
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter, sleep

import numpy as np
import torch

SEARCHES = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SEARCHES), str(SEARCHES / "diagnostics"), str(SEARCHES / "predictive")]
from _paths import MASK_RESULTS, TEACHER_RESULTS
from compare_masks_and_routes import write_csv
from compare_waypoint_teachers import cached_reference
from terrain_lookahead_teacher import run_terrain_teacher_scenario
from train_predictive_all_scenarios import scenario_score
from morphing_udp import MASK_SIZE, Record, Rover, SCENARIO_POSITIONS, udp

REFERENCE = MASK_RESULTS / "mask2_lookahead_updates_20261105_171752_582126Z"
PATCH_RECORDING = TEACHER_RESULTS / "scenario_headings_20261106_105844_598373Z"
HISTORICAL = [MASK_RESULTS / name for name in (
    "map4_specialist_20261106_110645_494212Z",
    "map4_aggressive_20261106_111947_179401Z",
    "map4_aggressive_mask3_20261106_115147_211420Z",
)]
PHASES = {"small": (0.02, 0.05, 0.10), "aggressive": (0.25, 0.50, 1.0)}
CASES = {(m, s) for m in range(1, 7) for s in range(1, 6)}


def fingerprint(candidate):
    return hashlib.sha256(np.asarray(candidate, dtype="<f8").tobytes()).hexdigest()


def read_scores(path):
    with path.open(newline="", encoding="utf-8") as handle:
        saved = list(csv.DictReader(handle))
    rows = [{"map": int(r["map"]), "scenario": int(r["scenario"]),
             "fitness": float(r["fitness"]), "collected": r["collected"] == "True"} for r in saved]
    if len(rows) != 30 or {(r["map"], r["scenario"]) for r in rows} != CASES:
        raise ValueError(f"Incomplete or duplicate scenario results: {path}")
    if not np.isfinite([r["fitness"] for r in rows]).all():
        raise ValueError(f"Non-finite fitness: {path}")
    return rows


def historical_runs():
    """Index completed full-teacher runs, including their exact chromosomes."""
    indexed = {}
    for folder in HISTORICAL:
        meta = json.loads((folder / "summary.json").read_text())
        if meta["lookahead_horizon"] != 4:
            raise ValueError("Cached experiment used another horizon")
        if (meta["torch_version"], meta["numpy_version"]) != (str(torch.__version__), np.__version__):
            raise ValueError("Historical experiments use different libraries; use their original local environment to avoid repeating tests.")
        if "mask_screen" in meta:
            definitions = [(folder / "proposed_candidate.npy", folder / "mask_teacher.csv",
                            folder / "mask_teacher_routes.json", meta["arms"]["mask_teacher"])]
        else:
            definitions = [(folder / row["name"] / "candidate.npy", folder / row["name"] / "teacher.csv",
                            folder / row["name"] / "teacher_routes.json", meta["arms"][row["name"]])
                           for row in meta["trials"] if row["valid_bounds"] and row["fitness"] is not None]
        for candidate_path, scores, routes, expected in definitions:
            candidate = np.load(candidate_path, allow_pickle=False)
            rows = read_scores(scores)
            assert abs(np.mean([r["fitness"] for r in rows])-expected["fitness"]) < 1e-12
            assert sum(r["collected"] for r in rows) == expected["collected"]
            assert routes.is_file()
            indexed[fingerprint(candidate)] = {"candidate": candidate, "scores": scores, "routes": routes,
                                               "source": str(candidate_path.resolve()), "seconds": expected["seconds"]}
    return indexed


def make_plan(original, patch, cache):
    masks = Rover(original.copy()).form_masks.numpy()
    lower, upper = (np.asarray(b) for b in udp.get_bounds())
    plan = []
    for stage, amounts in PHASES.items():
        for mode in range(4):
            first, last = mode*MASK_SIZE**2, (mode+1)*MASK_SIZE**2
            for amount in amounts:
                candidate = original.copy()
                candidate[first:last] = ((1-amount)*masks[mode]+amount*patch).astype(np.float32).ravel()
                assert np.array_equal(candidate[:first], original[:first]) and np.array_equal(candidate[last:], original[last:])
                valid = bool(np.isfinite(candidate).all() and np.all(candidate >= lower) and np.all(candidate <= upper))
                key = fingerprint(candidate)
                found = cache.get(key)
                if found:
                    assert np.array_equal(found["candidate"], candidate)
                plan.append({"stage": stage, "mask_index": mode, "amount": amount,
                             "key": key, "folder": f"{stage}/mask_{mode}_blend_{round(amount*100):02d}",
                             "valid_bounds": valid, "status": "reuse" if found else "pending",
                             "candidate": candidate, "cache": found})
    return plan


def run_checkpointed(candidate, folder, scenarios, legacy_environment=None, scenario_runner=None, result_prefix="teacher"):
    """Save every completed scenario so resume never repeats finished cases."""
    key = fingerprint(candidate)
    progress_file = folder / "progress.json"
    record, rows = Record(), []
    if progress_file.exists():
        progress = json.loads(progress_file.read_text())
        if progress["candidate_fingerprint"] != key:
            raise ValueError("Scenario checkpoint uses another candidate")
        rows = progress["rows"]
        if legacy_environment:
            for row in rows:
                row.setdefault("torch_version", legacy_environment["torch_version"])
                row.setdefault("numpy_version", legacy_environment["numpy_version"])
        # JSON turns defaultdicts into plain dicts. Keep Record's default list
        # factory so untouched scenarios still accept their first x/y entries.
        for map_index, map_routes in enumerate(progress["routes"]):
            for scenario_index, saved_route in enumerate(map_routes):
                record.data[map_index][scenario_index].update(saved_route)
        seen = [(r["map"]-1, r["scenario"]-1) for r in rows]
        if seen != scenarios[:len(rows)]:
            raise ValueError("Scenario checkpoint is not a complete prefix of this run")
    rover = Rover(candidate.copy())
    run_scenario = scenario_runner or run_terrain_teacher_scenario
    for m, s in scenarios[len(rows):]:
        result = run_scenario(rover, m, s, record, 4)
        row = {"map": m+1, "scenario": s+1, "fitness": scenario_score(result), "collected": float(result[0]) == 0}
        if legacy_environment:
            row.update(torch_version=str(torch.__version__), numpy_version=np.__version__)
        rows.append(row)
        progress = {"candidate_fingerprint": key, "rows": rows, "routes": record.data}
        temporary = folder / "progress.tmp"
        temporary.write_text(json.dumps(progress, default=lambda v: v.item()), encoding="utf-8")
        for attempt in range(6):
            try:
                temporary.replace(progress_file)
                break
            except PermissionError:
                # Windows cloud sync can briefly hold the previous checkpoint.
                if sys.platform != "win32" or attempt == 5:
                    raise
                sleep(.1*(attempt+1))
        print(f"  {folder.name} | case {len(rows)}/30 | fitness {row['fitness']:.6f}", flush=True)
    write_csv(folder / f"{result_prefix}.csv", rows)
    (folder / f"{result_prefix}_routes.json").write_text(json.dumps(record.data, default=lambda v: v.item()), encoding="utf-8")
    return rows


def run_portable(bundle, output, plan_only=False):
    """Continue packaged work; keep historical and mixed-environment scores separate."""
    manifest = json.loads((bundle / "inputs.json").read_text())
    original = np.load(bundle / "original.npy", allow_pickle=False)
    patch = np.load(bundle / "patch.npy", allow_pickle=False)
    for relative, expected in manifest["source_hashes"].items():
        if hashlib.sha256((SEARCHES.parent / relative).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Packaged source differs: {relative}")
    if fingerprint(original) != manifest["original_fingerprint"]:
        raise ValueError("Packaged original candidate differs")
    plan = make_plan(original, patch, {})
    scenarios = [(m-1, s-1) for m, s in sorted(CASES)]
    cache = manifest["completed"]
    partial = manifest["partial"]
    pending = [p for p in plan if p["key"] not in cache]
    remaining = sum(30-len(partial.get(p["key"], {}).get("rows", [])) for p in pending)
    print(f"Plan: {len(plan)} combinations; {len(cache)} completed sweeps reused; "
          f"{len(pending)} unfinished sweeps; {remaining} remaining scenario simulations.", flush=True)
    if plan_only:
        return
    output.mkdir(parents=True, exist_ok=True)
    environment = {"torch_version": str(torch.__version__), "numpy_version": np.__version__}
    identity = {**environment, "original_fingerprint": fingerprint(original),
                "source_hashes": manifest["source_hashes"], "horizon": 4}
    settings_file = output / "settings.json"
    if settings_file.exists() and json.loads(settings_file.read_text()) != identity:
        raise ValueError("This output folder belongs to another environment/source. Choose a new output folder.")
    settings_file.write_text(json.dumps(identity, indent=2), encoding="utf-8")
    # Reuse the baseline measured in these versions; other versions need their own control.
    reference = next((r for r in manifest["baselines"] if r["environment"] == environment), None)
    baseline_folder = output / "baseline"
    baseline_folder.mkdir(exist_ok=True)
    if reference:
        baseline_rows = reference["rows"]
        print("Reusing baseline from matching Torch/NumPy versions.", flush=True)
        write_csv(baseline_folder / "teacher.csv", baseline_rows)
    else:
        print("New library versions: evaluating a baseline control in this environment.", flush=True)
        baseline_rows = run_checkpointed(original, baseline_folder, scenarios, environment)
    baseline = float(np.mean([r["fitness"] for r in baseline_rows]))
    completed, best, winner = [], baseline, "baseline"
    start = perf_counter()
    np.save(output / "best_teacher_candidate.npy", original)
    for item in plan:
        if not item["valid_bounds"]:
            raise ValueError(f"Invalid bounds: {item['folder']}")
        folder = output / item["folder"]
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "candidate.npy", item["candidate"])
        saved = cache.get(item["key"])
        if saved:
            rows = saved["rows"]
            comparable = saved["environment"] == environment
            source = "cached_same_versions" if comparable else "historical_other_versions"
            write_csv(folder / "teacher.csv", rows)
            shutil.copy2(bundle / saved["routes"], folder / "teacher_routes.json")
        else:
            progress_file = folder / "progress.json"
            prefix = partial.get(item["key"])
            if prefix and not progress_file.exists():
                shutil.copy2(bundle / prefix["progress"], progress_file)
            legacy = prefix["environment"] if prefix else environment
            rows = run_checkpointed(item["candidate"], folder, scenarios, legacy)
            comparable = all(all(r[k] == v for k, v in environment.items()) for r in rows)
            source = "new" if comparable else "mixed_versions_checkpoint"
        if len(rows) != 30 or {(r["map"], r["scenario"]) for r in rows} != CASES:
            raise ValueError("Incomplete cached sweep")
        fitness = float(np.mean([r["fitness"] for r in rows]))
        row = {"stage": item["stage"], "mask_index": item["mask_index"], "amount": item["amount"],
               "fitness": fitness, "collected": sum(r["collected"] for r in rows),
               "candidate_fingerprint": item["key"], "result_source": source,
               "eligible_for_current_winner": comparable, "folder": item["folder"]}
        completed.append(row)
        if comparable and fitness < best:
            best, winner = fitness, item["folder"]
            np.save(output / "best_teacher_candidate.npy", item["candidate"])
        write_csv(output / "trials.csv", completed)
        summary = {**identity, "completed": len(completed), "planned": len(plan),
                   "complete": len(completed) == len(plan), "baseline_fitness": baseline,
                   "baseline_collected": sum(r["collected"] for r in baseline_rows),
                   "best_fitness": best, "winner": winner, "trials": completed,
                   "minutes_this_invocation": (perf_counter()-start)/60,
                   "actual_network_evaluated": False,
                   "note": "Historical/mixed-version scores are retained without rerunning completed cases, "
                           "but excluded from winner selection. Matching library versions do not guarantee "
                           "bit-identical hardware results. Teacher steering override only, not trained-network fitness."}
        (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"{len(completed)}/24 | {item['folder']} | {fitness:.9f} | {source}", flush=True)
    plot_results(output, completed, baseline)
    print(f"Finished. Current-environment winner: {winner} | {best:.9f}", flush=True)


def plot_results(output, completed, baseline):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    amounts = [a for values in PHASES.values() for a in values]
    matrix = np.full((4, 6), np.nan)
    for row in completed:
        matrix[row["mask_index"], amounts.index(row["amount"])] = row["fitness"]
    difference = matrix-baseline
    limit = max(float(np.nanmax(np.abs(difference))), 1e-6)
    fig, ax = plt.subplots(figsize=(12, 5), layout="constrained")
    im = ax.imshow(difference, cmap="RdYlGn_r", norm=TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit))
    for row in completed:
        i, j = row["mask_index"], amounts.index(row["amount"])
        reused = " H" if not row.get("eligible_for_current_winner", True) else (" R" if row["result_source"] != "new" else "")
        ax.text(j, i, f"{row['fitness']:.6f}\n{row['collected']}/30{reused}", ha="center", va="center", fontsize=9,
                color="white" if abs(difference[i, j]) > .65*limit else "black")
    ax.set(xticks=range(6), xticklabels=[f"{a:.0%}" for a in amounts], yticks=range(4),
           yticklabels=[f"Mask {m}" for m in range(4)], xlabel="Blend toward the same step-34 patch",
           title=f"Full teacher fitness (lower is better) | baseline {baseline:.6f}\nR = reused; H = other/mixed versions, descriptive only, excluded from winner")
    ax.axvline(2.5, color="black", linewidth=1)
    fig.colorbar(im, ax=ax, label="Fitness minus baseline")
    fig.savefig(output / "all_mask_blends.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", type=Path, help="Continue an existing output folder without repeating completed sweeps.")
    parser.add_argument("--plan-only", action="store_true", help="Validate cache and list pending combinations; run no journeys.")
    parser.add_argument("--bundle", type=Path, help="Portable input bundle with version-labelled completed results and checkpoints.")
    args = parser.parse_args()
    if args.output and args.resume:
        parser.error("Use --output or --resume, not both.")
    start = perf_counter()
    torch.set_num_threads(1)
    if args.bundle:
        if not args.output or args.resume:
            parser.error("--bundle requires --output and does not use --resume; rerun with the same --output to continue.")
        run_portable(args.bundle, args.output, args.plan_only)
        return
    original = np.load(REFERENCE / "best_teacher_candidate.npy", allow_pickle=False)
    assert np.array_equal(original, np.load(PATCH_RECORDING / "source_candidate.npy", allow_pickle=False))
    with np.load(PATCH_RECORDING / "persistent_slow_current_heading_patches.npz", allow_pickle=False) as saved:
        indices = np.flatnonzero(saved["recorded_steps"] == 34)
        assert len(indices) == 1
        patch = saved["patches"][int(indices[0])].copy()
    plan = make_plan(original, patch, historical_runs())
    printable = [{k: v for k, v in p.items() if k not in ("candidate", "cache")} for p in plan]
    counts = {"combinations": len(plan), "reuse": sum(p["status"] == "reuse" for p in plan),
              "new": sum(p["status"] == "pending" and p["valid_bounds"] for p in plan)}
    print(json.dumps({**counts, "plan": printable} if args.plan_only else counts, indent=2), flush=True)
    if args.plan_only:
        return
    output = args.resume or args.output or MASK_RESULTS / ("all_mask_blends_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%fZ"))
    settings = {"original_fingerprint": fingerprint(original), "source_step": 34,
                "source_patch_sha256": hashlib.sha256(patch.tobytes()).hexdigest(),
                "torch_version": str(torch.__version__), "numpy_version": np.__version__, "lookahead_horizon": 4,
                "physics_sha256": hashlib.sha256((SEARCHES.parent / "morphing_udp.py").read_bytes()).hexdigest(),
                "teacher_sha256": hashlib.sha256((SEARCHES / "predictive/terrain_lookahead_teacher.py").read_bytes()).hexdigest()}
    if args.resume:
        if json.loads((output / "settings.json").read_text()) != settings:
            raise ValueError("Resume inputs/settings/environment differ")
    else:
        output.mkdir(parents=True, exist_ok=False)
        (output / "settings.json").write_text(json.dumps(settings, indent=2)+"\n", encoding="utf-8")
        np.save(output / "starting_teacher_candidate.npy", original)
        np.save(output / "source_patch.npy", patch)
    (output / "plan.json").write_text(json.dumps(printable, indent=2)+"\n", encoding="utf-8")
    print("Results:", output, flush=True)
    baseline_rows, baseline_record = cached_reference(original, [(m-1, s-1) for m, s in sorted(CASES)])
    baseline = float(np.mean([r["fitness"] for r in baseline_rows]))
    baseline_folder = output / "baseline"
    baseline_folder.mkdir(exist_ok=True)
    write_csv(baseline_folder / "teacher.csv", baseline_rows)
    (baseline_folder / "teacher_routes.json").write_text(json.dumps(baseline_record.data), encoding="utf-8")
    completed = []
    best_fitness, best_candidate, winner = baseline, original.copy(), "baseline"
    scenarios = [(m, s) for m, items in enumerate(SCENARIO_POSITIONS) for s in range(len(items))]
    phase = None
    for item in plan:
        if item["stage"] != phase:
            phase = item["stage"]
            print(f"PHASE: {phase.upper()}", flush=True)
        folder = output / item["folder"]
        folder.mkdir(parents=True, exist_ok=True)
        candidate = item["candidate"]
        if not item["valid_bounds"]:
            print(f"Skip invalid bounds: {item['folder']}", flush=True)
            continue
        expected_path = folder / "candidate.npy"
        if expected_path.exists():
            assert np.array_equal(np.load(expected_path, allow_pickle=False), candidate)
        else:
            np.save(expected_path, candidate)
        if (folder / "teacher.csv").is_file() and (folder / "teacher_routes.json").is_file():
            rows = read_scores(folder / "teacher.csv")
            result_source = "checkpoint"
        elif item["cache"]:
            shutil.copy2(item["cache"]["scores"], folder / "teacher.csv")
            shutil.copy2(item["cache"]["routes"], folder / "teacher_routes.json")
            rows = read_scores(folder / "teacher.csv")
            result_source = item["cache"]["source"]
        else:
            print(f"NEW: {item['folder']} | full 30 scenarios", flush=True)
            rows = run_checkpointed(candidate, folder, scenarios)
            result_source = "new"
        fitness = float(np.mean([r["fitness"] for r in rows]))
        row = {"stage": phase, "mask_index": item["mask_index"], "amount": item["amount"],
               "fitness": fitness, "collected": sum(r["collected"] for r in rows),
               "candidate_fingerprint": item["key"], "result_source": result_source,
               "folder": item["folder"]}
        completed.append(row)
        (folder / "completed.json").write_text(json.dumps(row, indent=2)+"\n", encoding="utf-8")
        if fitness < best_fitness:
            best_fitness, best_candidate, winner = fitness, candidate.copy(), item["folder"]
        np.save(output / "best_teacher_candidate.npy", best_candidate)
        write_csv(output / "trials.csv", completed)
        summary = {**settings, "complete": len(completed) == 24, "completed": len(completed),
                   "planned": 24, "baseline_fitness": baseline, "baseline_collected": sum(r["collected"] for r in baseline_rows),
                   "winner": winner, "best_fitness": best_fitness, "trials": completed,
                   "actual_network_evaluated": False, "minutes_this_invocation": (perf_counter()-start)/60,
                   "note": "All proposals start from the same original masks. Small phase precedes aggressive phase. "
                           "Full results are reused only for identical chromosomes, horizon, and library versions. "
                           "Known challenge cases, not unseen validation. Teacher results require the steering override. "
                           "No neural training or actual-network evaluation. Earlier champion files remain unchanged."}
        (output / "summary.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
        print(f"DONE {len(completed)}/24: {item['folder']} | {fitness:.9f} | {row['collected']}/30 | {result_source}", flush=True)
    plot_results(output, completed, baseline)
    print(f"Complete. Best: {winner} | {best_fitness:.9f}\nResults: {output}", flush=True)
    if sys.platform == "win32":
        import winsound
        winsound.MessageBeep()


if __name__ == "__main__":
    main()
