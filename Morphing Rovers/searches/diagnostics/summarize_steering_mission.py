"""Verify a completed mission-fitness DE run and plot its saved results.

Accept the search folder containing summary.json, locally or after downloading
Kaggle outputs. This reports and plots existing recordings; no new simulations.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "predictive"))
import search_steering_mission_de as search
from compare_all_mask_blends import fingerprint, read_scores
from test_merged_sigmoid_scales import verify_routes
from morphing_udp import Rover, SCENARIO_POSITIONS, udp


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Folder containing the completed search summary.json")
    args = parser.parse_args()
    run = args.run.resolve()
    summary = json.loads((run / "summary.json").read_text())
    assert summary["complete"]
    settings = summary["settings"]
    assert settings["torch_version"] == str(torch.__version__) and settings["numpy_version"] == np.__version__, "Verify in the evaluation environment before using route reconstruction"
    evaluations = json.loads((run / "evaluations.json").read_text())
    calls = json.loads((run / "objective_calls.json").read_text())
    assert len(calls) == summary["objective_calls"] <= 32
    assert len(evaluations) == summary["distinct_search_and_reference_candidates"] <= 34
    indexed = {r["candidate_fingerprint"]: r for r in evaluations}
    assert len(indexed) == len(evaluations)
    working = summary["references"]["working_candidate"]
    previous_best = summary["references"]["fitness_reference"]
    previous_collection = summary["references"]["collection_reference"]
    source = np.load(run / working["folder"] / "candidate.npy", allow_pickle=False)
    old_parameters = dict(Rover(source.copy()).Control.named_parameters())
    reference_keys = {r["candidate_fingerprint"] for r in summary["references"].values()}
    checks, scores, candidates = {}, {}, {}
    for row in evaluations:
        key, folder = row["candidate_fingerprint"], run / row["folder"]
        candidate = np.load(folder / "candidate.npy", allow_pickle=False)
        assert fingerprint(candidate) == key
        rows = read_scores(folder / "network.csv")
        assert abs(np.mean([r["fitness"] for r in rows])-row["fitness"]) < 1e-12
        assert sum(r["collected"] for r in rows) == row["collected"]
        checks[key] = verify_routes(rows, folder / "network_routes.json")
        if key not in reference_keys:
            assert np.array_equal(candidate[:484], source[:484]) and np.array_equal(candidate[-7:], source[-7:])
            for name, value in Rover(candidate.copy()).Control.named_parameters():
                if name in ("output.weight", "output.bias"):
                    assert torch.equal(value[0], old_parameters[name][0])
                else:
                    assert torch.equal(value, old_parameters[name]), name
        scores[key], candidates[key] = rows, candidate
    winner, collection = summary["fitness_winner"], summary["collection_winner"]
    best_search = min(calls, key=lambda r: r["fitness"])
    changed_calls = [r for r in calls if r["candidate_fingerprint"] != working["candidate_fingerprint"]]
    best_changed = min(changed_calls, key=lambda r: r["fitness"]) if changed_calls else None
    np.save(run / "best_search_candidate.npy", candidates[best_search["candidate_fingerprint"]])
    assert fingerprint(np.load(run / "best_search_candidate.npy", allow_pickle=False)) == best_search["candidate_fingerprint"]
    assert np.array_equal(np.load(run / "best_candidate.npy", allow_pickle=False), candidates[winner["candidate_fingerprint"]])
    assert np.array_equal(np.load(run / "best_collection_candidate.npy", allow_pickle=False), candidates[collection["candidate_fingerprint"]])
    for key, expected in summary["confirmed_new_winners"].items():
        folder = run / "confirmations" / key[:16]
        repeated = read_scores(folder / "network.csv")
        assert repeated == scores[key], "Winner confirmation differs by scenario"
        verify_routes(repeated, folder / "network_routes.json")
    source_rows, winner_rows = scores[working["candidate_fingerprint"]], scores[winner["candidate_fingerprint"]]
    search_rows = scores[best_search["candidate_fingerprint"]]
    source_flags = np.array([r["collected"] for r in source_rows])
    new_flags = np.array([r["collected"] for r in winner_rows])
    search_flags = np.array([r["collected"] for r in search_rows])
    improved = sum(r["fitness"] < working["fitness"] for r in calls)
    beating_best = sum(r["fitness"] < previous_best["fitness"] for r in calls)
    global_improvement = winner["fitness"] < previous_best["fitness"]
    collection_improvement = (collection["collected"], -collection["fitness"]) > (previous_collection["collected"], -previous_collection["fitness"])
    verdict = ("promising_fitness_improvement" if global_improvement else
               "collection_tradeoff_only" if collection_improvement else "no_improvement_within_budget")
    progress = []
    for generation in range(summary["generations_completed"]+1):
        taken = calls[:8*(generation+1)]
        best = min(taken, key=lambda r: r["fitness"])
        progress.append({"generation": generation, "objective_calls_so_far": len(taken),
                         "best_search_fitness": best["fitness"], "its_collections": best["collected"]})
    selected = [{"method": name, **summary["references"][name]} for name in search.REFERENCES]
    selected.append({"method": "best_search_proposal", **best_search})
    selected.extend([{"method": "selected_fitness_winner", **winner}, {"method": "selected_collection_winner", **collection}])
    write_csv(run / "comparison.csv", [{k: r[k] for k in ("method", "fitness", "collected", "candidate_fingerprint")} for r in selected])
    per_case = [{"map": a["map"], "scenario": a["scenario"], "working_fitness": a["fitness"],
                 "selected_fitness": b["fitness"], "fitness_change": b["fitness"]-a["fitness"],
                 "working_collected": a["collected"], "selected_collected": b["collected"]}
                for a, b in zip(source_rows, winner_rows)]
    write_csv(run / "selected_scenario_comparison.csv", per_case)
    search_per_case = [{"map": a["map"], "scenario": a["scenario"], "working_fitness": a["fitness"],
                        "best_search_fitness": b["fitness"], "fitness_change": b["fitness"]-a["fitness"],
                        "working_collected": a["collected"], "best_search_collected": b["collected"]}
                       for a,b in zip(source_rows, search_rows)]
    write_csv(run / "best_search_scenario_comparison.csv", search_per_case)
    write_csv(run / "generation_progress.csv", progress)
    report = {"complete": True, "verdict": verdict, "best_search_proposal": best_search, "best_changed_proposal": best_changed,
              "search_fitness_improvement_percent_vs_working": 100*(working["fitness"]-best_search["fitness"])/working["fitness"],
              "fitness_improvement_percent_vs_working": 100*(working["fitness"]-winner["fitness"])/working["fitness"],
              "fitness_improvement_percent_vs_previous_best": 100*(previous_best["fitness"]-winner["fitness"])/previous_best["fitness"],
              "objective_calls_beating_working": improved, "objective_calls_beating_previous_best": beating_best,
              "best_search_gained_collections_vs_working": [[r["map"],r["scenario"]] for i,r in enumerate(search_rows) if search_flags[i] and not source_flags[i]],
              "best_search_lost_collections_vs_working": [[r["map"],r["scenario"]] for i,r in enumerate(search_rows) if source_flags[i] and not search_flags[i]],
              "selected_gained_collections_vs_working": [[r["map"],r["scenario"]] for i,r in enumerate(winner_rows) if new_flags[i] and not source_flags[i]],
              "selected_lost_collections_vs_working": [[r["map"],r["scenario"]] for i,r in enumerate(winner_rows) if source_flags[i] and not new_flags[i]],
              "generation_progress": progress, "selected_candidates": selected,
              "completed_scenario_journeys": 30*(len(evaluations)+len(summary["confirmed_new_winners"])),
              "maximum_reconstructed_route_fitness_error": max(c["maximum_route_fitness_error"] for c in checks.values()),
              "all_search_candidate_scopes_verified": True, "saved_winner_confirmations_match_every_case": True,
              "note": "One seed and a three-generation pilot; deterministic winner confirmation establishes saved-candidate reproducibility, not independent evidence of optimizer reliability or unseen-map generalization."}
    (run / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    plot(run, calls, selected, source_rows, search_rows)
    if best_search["candidate_fingerprint"] != working["candidate_fingerprint"]:
        route_plot(run, working, best_search, search_rows)
    print(json.dumps(report, indent=2), flush=True)


def plot(run, calls, selected, source_rows, winner_rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), layout="constrained")
    x = np.arange(1, len(calls)+1)
    values = np.array([r["fitness"] for r in calls])
    axes[0].scatter(x, values, alpha=.6, s=22, label="Proposal fitness")
    axes[0].plot(x, np.minimum.accumulate(values), color="tab:blue", label="Best search so far")
    changed = np.array([r["candidate_fingerprint"] != selected[0]["candidate_fingerprint"] for r in calls])
    changed_best = np.minimum.accumulate(np.where(changed, values, np.inf))
    changed_best[~np.isfinite(changed_best)] = np.nan
    axes[0].plot(x, changed_best, color="tab:orange", linestyle=":", label="Best changed proposal")
    axes[0].axhline(selected[1]["fitness"], color="green", linestyle="--", label="Previous fitness winner")
    axes[0].set(xlabel="Objective call", ylabel="Fitness (lower is better)", title="Actual mission-score search")
    axes[0].legend(fontsize=8)
    labels = ["Working", "Old fitness", "Old collection", "Best DE", "Selected fitness", "Selected collection"]
    bars = axes[1].bar(labels, [r["fitness"] for r in selected])
    for bar, row in zip(bars, selected):
        axes[1].text(bar.get_x()+bar.get_width()/2, bar.get_height(), f"{row['fitness']:.3f}\n{row['collected']}/30", ha="center", va="bottom", fontsize=9)
    axes[1].set(ylabel="Mean fitness", title="Freshly measured references and winners", ylim=(0, max(r["fitness"] for r in selected)*1.2))
    axes[1].tick_params(axis="x", labelrotation=30)
    delta = np.array([b["fitness"]-a["fitness"] for a,b in zip(source_rows,winner_rows)])
    axes[2].bar(np.arange(30), delta, color=np.where(delta < 0, "tab:green", "tab:red"))
    axes[2].axhline(0, color="black", linewidth=.7)
    axes[2].set(xticks=np.arange(30), xticklabels=[f"{r['map']}.{r['scenario']}" for r in source_rows],
                ylabel="Best DE minus working fitness", title="Per scenario: negative is better")
    axes[2].tick_params(axis="x", labelrotation=90, labelsize=7)
    fig.savefig(run / "mission_search_comparison.png", dpi=140)
    plt.close(fig)


def route_plot(run, working, winner, rows):
    import matplotlib.pyplot as plt
    old = json.loads((run / working["folder"] / "network_routes.json").read_text())
    new = json.loads((run / winner["folder"] / "network_routes.json").read_text())
    fig, axes = plt.subplots(6, 5, figsize=(15, 19), layout="constrained")
    for row in rows:
        m,s = row["map"]-1,row["scenario"]-1
        ax, a, b = axes[m,s], old[m][s], new[m][s]
        ax.imshow(udp.env.heightmaps[m].flip(0).numpy(), origin="lower", cmap="terrain")
        ax.plot(a["x"], a["y"], color="white", alpha=.7, linewidth=.7)
        ax.plot(b["x"], b["y"], color="black", linewidth=1.)
        target = np.asarray(SCENARIO_POSITIONS[m][s][2:4])
        ax.scatter(target[0],target[1],marker="D",color="red",s=22)
        ax.scatter(b["x"][0],b["y"][0],color="blue",s=15)
        ax.scatter(b["x"][-1],b["y"][-1],color="orange",s=15)
        ax.set_title(f"Map {m+1}, S{s+1}: {'collected' if row['collected'] else 'failed'}", fontsize=9)
        ax.set_xticks([]);ax.set_yticks([])
    fig.suptitle("Best DE proposal (black), working reference (white); start blue, end orange, target red")
    fig.savefig(run / "best_search_routes.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
