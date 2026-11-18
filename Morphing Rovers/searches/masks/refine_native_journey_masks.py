"""Refine individual masks on the current saved NN's own terrain observations.

Record native journeys without steering overrides, screen four independent small
cell edits, then run eligible proposals through all 30 complete native missions.
Recorded-patch gains are a screening proxy, not mission improvements. All cases
are known challenge cases; the screening split is not unseen-map validation.
"""
import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

SEARCHES = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SEARCHES), str(SEARCHES / "predictive"), str(Path(__file__).resolve().parent)]
from _paths import BASELINES, MASK_RESULTS, ROOT
import search_mask_coverage as coverage
import compare_convolutions_and_morph_requests as pilot
from compare_all_mask_blends import fingerprint, read_scores, run_checkpointed
from test_merged_sigmoid_scales import verify_routes
from morphing_udp import Rover, udp, velocity_function

SOURCE = BASELINES / "best_conv2_kaggle_2_300927.npy"


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record_source(source, metadata, output):
    """Observe the exact patch passed to velocity_calculation before morphing."""
    folder = output / "baseline"
    folder.mkdir(exist_ok=True)

    def observe_journey(rover, m, s, record, unused):
        patches, factors, active = [], [], []
        original_velocity = rover.velocity_calculation

        def observe(mode_view):
            speed = original_velocity(mode_view)
            values = [float(velocity_function(mask, mode_view)) for mask in rover.form_masks]
            assert float(speed) == values[int(rover.current_mode)]
            patches.append(mode_view.detach().numpy().copy())
            factors.append(values)
            active.append(int(rover.current_mode))
            return speed

        rover.velocity_calculation = observe
        try:
            result = pilot.native(rover, m, s, record, unused)
        finally:
            rover.velocity_calculation = original_velocity
        np.savez_compressed(folder / f"patches_{m}_{s}.npz", patches=np.asarray(patches),
                            factors=np.asarray(factors), active=np.asarray(active))
        return result

    rows = run_checkpointed(source, folder, [(m,s) for m in range(6) for s in range(5)],
                            scenario_runner=observe_journey, result_prefix="network")
    verify_routes(rows, folder / "network_routes.json")
    assert rows == read_scores(ROOT / metadata["scores"])
    assert json.loads((folder / "network_routes.json").read_text()) == json.loads(
        (ROOT / metadata["routes"]).read_text()), "Observation changed the baseline route"
    return rows, *load_recordings(folder)


def load_recordings(folder):
    patches, factors, active, groups = [], [], [], []
    for case in range(30):
        m, s = divmod(case, 5)
        with np.load(folder / f"patches_{m}_{s}.npz", allow_pickle=False) as data:
            patches.append(data["patches"])
            factors.append(data["factors"])
            active.append(data["active"])
            groups.append(np.full(len(data["active"]), case))
    return tuple(np.concatenate(values) for values in (patches, factors, active, groups))


def diagnostics(factors, active, groups, rows, output):
    best = factors.max(axis=1)
    modes = []
    for mode in range(4):
        other = np.delete(factors, mode, axis=1).max(axis=1)
        modes.append({"mask_index": mode, "movement_usage_percent": float(100*np.mean(active == mode)),
                      "best_match_percent": float(100*np.mean(factors.argmax(axis=1) == mode)),
                      "case_balanced_removal_loss": coverage.average(best-other, np.ones(len(best), bool), groups)})
    cases = []
    for case, row in enumerate(rows):
        subset = groups == case
        used = factors[subset, active[subset]]
        cases.append({**row, "movement_steps": int(subset.sum()), "mean_active_speed": float(used.mean()),
                      "mean_best_speed": float(best[subset].mean()),
                      "even_best_below_half_percent": float(100*np.mean(best[subset] < .5))})
    save_json(output / "mask_diagnostics.json", {"patches": len(best), "masks": modes, "cases": cases})
    coverage.write_csv(output / "case_diagnostics.csv", cases)
    for row in modes:
        print(f"Mask {row['mask_index']} | movement use {row['movement_usage_percent']:.1f}% | "
              f"removal speed loss {row['case_balanced_removal_loss']:.6f}", flush=True)
    for row in cases:
        if not row["collected"]:
            print(f"Failed M{row['map']} S{row['scenario']} | active speed {row['mean_active_speed']:.3f} | "
                  f"best available {row['mean_best_speed']:.3f} | all masks below half speed "
                  f"{row['even_best_below_half_percent']:.1f}% of steps", flush=True)
    return cases


def proposals(source, patches, factors, active, groups, output):
    flat = patches.reshape(-1, 121).astype(float)
    norms = np.linalg.norm(flat, axis=1)
    masks = Rover(source.copy()).form_masks.numpy()
    train, held = groups % 5 < 3, groups % 5 >= 3
    lower, upper = map(np.asarray, udp.get_bounds())
    baseline_error = max(float(abs(coverage.speeds_from_products(float(mask.ravel().astype(float) @ mask.ravel().astype(float)),
                         flat @ mask.ravel().astype(float), norms)-factors[:,mode]).max()) for mode,mask in enumerate(masks))
    assert baseline_error < 2e-6, baseline_error
    results = []
    for mode, mask in enumerate(masks):
        changed, history = coverage.search_one(mask, mode, flat, factors, active, groups, train,
                                              np.random.default_rng(44+mode))
        candidate = source.copy()
        first, last = mode*121, (mode+1)*121
        candidate[first:last] = changed.ravel()
        assert np.array_equal(candidate[:first], source[:first])
        assert np.array_equal(candidate[last:], source[last:])  # Includes every NN/config value.
        assert candidate[first+60] == source[first+60]
        assert np.isfinite(candidate).all() and np.all(candidate >= lower) and np.all(candidate <= upper)
        assert np.array_equal(candidate, np.asarray(Rover(candidate.copy()).chromosome))
        with torch.no_grad():
            speeds = np.array([float(velocity_function(torch.from_numpy(changed), torch.from_numpy(p))) for p in patches])
        fast = coverage.speeds_from_products(float(changed.ravel().astype(float) @ changed.ravel().astype(float)),
                                            flat @ changed.ravel().astype(float), norms)
        error = float(abs(speeds-fast).max())
        assert error < 2e-6, error
        training = coverage.assess(speeds, mode, factors, active, groups, train)
        screening = coverage.assess(speeds, mode, factors, active, groups, held)
        eligible = all(r["passes_guards"] and r["objective"] > 1e-7 for r in (training, screening))
        folder = output / f"mask_{mode}"
        folder.mkdir(exist_ok=True)
        np.save(folder / "candidate.npy", candidate)
        coverage.write_csv(folder / "cell_trials.csv", history)
        row = {"mask_index": mode, "folder": folder.name, "eligible": bool(eligible),
               "changed_cells": int(np.count_nonzero(changed != mask)),
               "maximum_cell_change": float(abs(changed-mask).max()), "training": training,
               "screening": screening, "fast_formula_max_error": error,
               "candidate_fingerprint": fingerprint(candidate)}
        save_json(folder / "screen.json", row)
        results.append(row)
        print(f"Mask {mode} | {row['changed_cells']} cells changed | train {training['objective']:+.7f} | "
              f"screen {screening['objective']:+.7f} | {'full journey test' if eligible else 'screen rejected'}", flush=True)
    coverage.plot_masks(output, source, results)
    save_json(output / "screen_summary.json", {"baseline_formula_error": baseline_error, "proposals": results})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--reuse-screen", type=Path, help="Reuse exact native observations for two smaller mask-3 edits")
    args = parser.parse_args()
    if args.output and args.resume:
        parser.error("Use --output or --resume, not both")
    started = perf_counter()
    torch.set_num_threads(1)
    source = np.load(SOURCE, allow_pickle=False)
    metadata = json.loads(SOURCE.with_suffix(".json").read_text())
    assert fingerprint(source) == metadata["candidate_fingerprint"]
    assert digest(SOURCE) == metadata["file_sha256"]
    assert metadata["torch_version"] == str(torch.__version__) and metadata["numpy_version"] == np.__version__
    settings = {"source": str(SOURCE.relative_to(ROOT)), "fingerprint": fingerprint(source),
                "torch_version": str(torch.__version__), "numpy_version": np.__version__,
                "source_hashes": {str(p.relative_to(ROOT)): digest(p) for p in (
                    Path(__file__), Path(coverage.__file__), ROOT / "morphing_udp.py",
                    Path(pilot.__file__), SEARCHES / "masks/compare_all_mask_blends.py")},
                "coordinate_steps": list(coverage.STEPS), "limits": coverage.LIMITS,
                "teacher_override": False, "neural_training": False, "seed": 44}
    if args.reuse_screen:
        previous = json.loads((args.reuse_screen / "settings.json").read_text())
        for key in ("fingerprint", "torch_version", "numpy_version", "coordinate_steps", "limits"):
            assert previous[key] == settings[key], key
        for key, value in previous["source_hashes"].items():
            if key != str(Path(__file__).relative_to(ROOT)):
                assert digest(ROOT / key) == value, key
        settings["reused_screen"] = str(args.reuse_screen.resolve())
        settings["reused_screen_sha256"] = digest(args.reuse_screen / "screen_summary.json")
        settings["reused_proposal_sha256"] = digest(args.reuse_screen / "mask_3/candidate.npy")
        settings["mask_3_fractions"] = [.25, .5]
    output = args.resume or args.output or MASK_RESULTS / (
        "native_journey_masks_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%fZ"))
    if args.resume:
        assert json.loads((output / "settings.json").read_text()) == settings
    else:
        output.mkdir(parents=True, exist_ok=False)
        save_json(output / "settings.json", settings)
    print("Results:", output, flush=True)
    if args.reuse_screen:
        reference = args.reuse_screen / "baseline"
        baseline_rows = read_scores(reference / "network.csv")
        assert baseline_rows == read_scores(ROOT / metadata["scores"])
        assert json.loads((reference / "network_routes.json").read_text()) == json.loads((ROOT / metadata["routes"]).read_text())
        patches, factors, active, groups = load_recordings(reference)
        print("Reusing verified native observations; no baseline journeys repeated.", flush=True)
    else:
        baseline_rows, patches, factors, active, groups = record_source(source, metadata, output)
    cases = diagnostics(factors, active, groups, baseline_rows, output)
    if (output / "screen_summary.json").exists():
        screened = json.loads((output / "screen_summary.json").read_text())["proposals"]
    elif args.reuse_screen:
        full = np.load(args.reuse_screen / "mask_3/candidate.npy", allow_pickle=False)
        previous_screen = json.loads((args.reuse_screen / "mask_3/screen.json").read_text())
        assert fingerprint(full) == previous_screen["candidate_fingerprint"]
        assert np.array_equal(full[:363], source[:363]) and np.array_equal(full[484:], source[484:])
        screened = []
        lower, upper = map(np.asarray, udp.get_bounds())
        for fraction in (.25, .5):
            candidate = source.copy()
            candidate[363:484] = (source[363:484] + fraction*(full[363:484]-source[363:484])).astype(np.float32)
            assert candidate[423] == source[423]
            assert np.array_equal(candidate, np.asarray(Rover(candidate.copy()).chromosome))
            assert np.isfinite(candidate).all() and np.all(candidate >= lower) and np.all(candidate <= upper)
            assert np.array_equal(candidate[:363], source[:363]) and np.array_equal(candidate[484:], source[484:])
            folder = output / f"mask_3_fraction_{str(fraction).replace('.', '_')}"
            folder.mkdir(exist_ok=True)
            np.save(folder / "candidate.npy", candidate)
            mask = Rover(candidate.copy()).form_masks[3]
            with torch.no_grad():
                speeds = np.array([float(velocity_function(mask, torch.from_numpy(p))) for p in patches])
            metrics = [coverage.assess(speeds, 3, factors, active, groups, part) for part in (groups%5 < 3, groups%5 >= 3)]
            row = {"folder": folder.name, "mask_index": 3, "fraction": fraction,
                   "candidate_fingerprint": fingerprint(candidate),
                   "eligible": bool(all(r["passes_guards"] and r["objective"] > 1e-7 for r in metrics)),
                   "training": metrics[0], "screening": metrics[1]}
            save_json(folder / "screen.json", row)
            screened.append(row)
        save_json(output / "screen_summary.json", {"proposals": screened})
    else:
        screened = proposals(source, patches, factors, active, groups, output)
    baseline_fitness = float(np.mean([r["fitness"] for r in baseline_rows]))
    results, best_fitness, winner = [], baseline_fitness, "baseline"
    for row in screened:
        if not row["eligible"]:
            continue
        folder = output / row["folder"]
        candidate = np.load(folder / "candidate.npy", allow_pickle=False)
        result = pilot.evaluate(row["folder"], candidate, folder, output)
        changed_rows = read_scores(folder / "network.csv")
        result["lost_collections"] = [f"M{a['map']} S{a['scenario']}" for a,b in zip(baseline_rows,changed_rows)
                                      if a["collected"] and not b["collected"]]
        result["gained_collections"] = [f"M{a['map']} S{a['scenario']}" for a,b in zip(baseline_rows,changed_rows)
                                        if not a["collected"] and b["collected"]]
        results.append(result)
        if not result["lost_collections"] and result["fitness"] < best_fitness:
            best_fitness, winner = result["fitness"], row["folder"]
        save_json(output / "mission_trials.json", results)
    confirmation = None
    if winner != "baseline":
        candidate = np.load(output / winner / "candidate.npy", allow_pickle=False)
        confirmation = pilot.evaluate("independent_repeat", candidate, output / "confirmation", output)
        first = output / winner
        assert read_scores(first / "network.csv") == read_scores(output / "confirmation/network.csv")
        assert json.loads((first / "network_routes.json").read_text()) == json.loads((output / "confirmation/network_routes.json").read_text())
    best_candidate = source if winner == "baseline" else np.load(output / winner / "candidate.npy", allow_pickle=False)
    np.save(output / "best_candidate.npy", best_candidate)
    summary = {"baseline_fitness": baseline_fitness, "baseline_collected": sum(r["collected"] for r in baseline_rows),
               "winner": winner, "best_fitness": best_fitness, "best_fingerprint": fingerprint(best_candidate),
               "screened": screened, "missions": results, "confirmation": confirmation,
               "minutes": (perf_counter()-started)/60, "native_network_only": True,
               "note": "Independent small mask edits; no NN weights, activations, or centre cells change. "
                       "Screening uses known recorded routes. Native full journeys decide; winner must preserve "
                       "every baseline collection and improve mean fitness. Original protected files unchanged."}
    save_json(output / "summary.json", summary)
    print(f"Finished | winner {winner} | fitness {best_fitness:.9f} | {summary['minutes']:.2f} minutes", flush=True)
    if sys.platform == "win32":
        import winsound
        winsound.MessageBeep()


if __name__ == "__main__":
    main()
