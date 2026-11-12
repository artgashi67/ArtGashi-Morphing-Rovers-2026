"""Inspect one lost lin4 collection: paths, teacher recovery and memory probe.

Default Map 3, Scenario 5. No training or chromosome changes. A teacher takeover
is an external steering diagnostic, not an exported-network improvement.
"""

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

SEARCHES = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SEARCHES / "predictive"), str(SEARCHES)]
import train_four_step_steering as original
from _paths import TEACHER_RESULTS
from diagnose_lost_sample import describe, observe_student, saved_score, takeover, write_csv
from morphing_udp import Rover, SAMPLE_RADIUS, SCENARIO_POSITIONS, udp

SOURCE = original.PREDICTIVE_RESULTS / "four_step_steering_20261106_144038_138607Z"
TRAINED = original.PREDICTIVE_RESULTS / "lin4_steering_20261110_173335_030654Z"


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, default=lambda scalar: scalar.item()), encoding="utf-8")


def fixed_path_memory_probe(source, trained, m, s):
    """Hold source physical observations fixed; vary only the trained NN memory.

    Carried-memory commands are not executed. This is a forced-observation
    diagnostic, not a new rover journey or a causal test of the actual failure.
    """
    folder = SOURCE / "cases" / f"map_{m+1}_scenario_{s+1}"
    with np.load(folder / "observed_examples.npz", allow_pickle=False) as saved:
        states = torch.from_numpy(saved["states"].copy())
        memories = torch.from_numpy(saved["input_memories"].copy())
        features = torch.from_numpy(saved["features"].copy())
        targets = saved["teacher_targets"].copy()
    with (folder / "student_vs_teacher.csv").open(newline="", encoding="utf-8") as handle:
        observations = list(csv.DictReader(handle))
    old, new = Rover(source.copy()).Control, Rover(trained.copy()).Control
    carried = torch.zeros(40)
    rows = []
    maximum_source_error = 0.
    for i, obs in enumerate(observations):
        position = np.array([float(obs["x"]), float(obs["y"])])
        landscape, _ = udp.env.extract_local_view(position, np.radians(float(obs["heading_degrees"])), m)
        with torch.no_grad():
            old_mode, old_turn, old_features = old(landscape, states[i], memories[i])
            fixed_mode, fixed_turn, _ = new(landscape, states[i], memories[i])
            carried_mode, carried_turn, next_carried = new(landscape, states[i], carried)
        maximum_source_error = max(maximum_source_error, float((old_features.flatten()-features[i]).abs().max()))
        rows.append({"step": i+1, "teacher_target": float(targets[i]),
                     "source_command": float(old_turn.item()),
                     "trained_with_recorded_memory": float(fixed_turn.item()),
                     "trained_with_carried_memory": float(carried_turn.item()),
                     "memory_input_rmse": float((carried.flatten()-memories[i]).square().mean().sqrt()),
                     "fixed_request_matches_source": bool((fixed_mode > 0).item() == (old_mode > 0).item()),
                     "carried_request_matches_source": bool((carried_mode > 0).item() == (old_mode > 0).item())})
        carried = next_carried.detach().flatten()
    assert maximum_source_error < 1e-5
    target = np.array([r["teacher_target"] for r in rows])
    fixed = np.array([r["trained_with_recorded_memory"] for r in rows])
    carried_values = np.array([r["trained_with_carried_memory"] for r in rows])
    before = np.array([r["source_command"] for r in rows])
    summary = {"source_feature_reconstruction_maximum_error": maximum_source_error,
               "observations": len(rows), "source_turn_mae_degrees": float(np.mean(abs(before-target))*45),
               "trained_recorded_memory_turn_mae_degrees": float(np.mean(abs(fixed-target))*45),
               "trained_carried_memory_turn_mae_degrees": float(np.mean(abs(carried_values-target))*45),
               "mean_command_change_from_memory_degrees": float(np.mean(abs(carried_values-fixed))*45),
               "maximum_command_change_from_memory_degrees": float(np.max(abs(carried_values-fixed))*45),
               "mean_memory_input_rmse": float(np.mean([r["memory_input_rmse"] for r in rows])),
               "fixed_request_sign_changes": sum(not r["fixed_request_matches_source"] for r in rows),
               "carried_request_sign_changes": sum(not r["carried_request_matches_source"] for r in rows),
               "note": "Physical observations are held to the source path; proposed commands are not executed. "
                       "This isolates command sensitivity to memory on that sequence, not actual journey fitness. "
                       "Teacher-target comparisons assume matching morph-request signs."}
    return rows, summary


def plot(output, m, s, routes, metrics, observed, memory_rows, teacher_name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    target = SCENARIO_POSITIONS[m][s][2:4].numpy()
    colors = {"source_nn": "grey", "lin4_nn": "tab:orange", teacher_name: "tab:green"}
    labels = {"source_nn": "Source NN (collected)", "lin4_nn": "lin4 NN (missed)", teacher_name: "Teacher after near miss"}
    fig, axes = plt.subplots(2,3,figsize=(16,9),layout="constrained")
    for ax in [axes[0,0], axes[0,1]]:
        udp._plot_trajectory_of_single_scenario(m,s,ax,routes["source_nn"])
        ax.lines[0].set_visible(False)
        for name, record in routes.items():
            r = record[m][s]
            ax.plot(r["x"],r["y"],color=colors[name],label=labels[name],linewidth=1.2)
        ax.add_patch(Circle(target,SAMPLE_RADIUS,fill=False,color="red",linewidth=1.5))
    axes[0,0].set_title("Saved NN paths and teacher recovery")
    axes[0,0].legend(fontsize=8)
    axes[0,1].set(xlim=(target[0]-100,target[0]+100),ylim=(target[1]-100,target[1]+100),title="Near sample: red circle is collection radius")
    closest = metrics["lin4_nn"]["closest_after_step"]
    for name, record in routes.items():
        r = record[m][s]
        distances = np.linalg.norm(np.column_stack([r["x"],r["y"]])-target,axis=1)
        axes[0,2].plot(range(len(distances)),distances,label=labels[name],color=colors[name])
    axes[0,2].axhline(SAMPLE_RADIUS,color="red",linestyle="--")
    axes[0,2].axvline(closest,color="black",linestyle=":",label="lin4 closest endpoint")
    axes[0,2].set(title="Distance to sample",xlabel="Completed movement steps",ylabel="Distance")
    axes[0,2].legend(fontsize=8)
    steps = [r["step"] for r in observed]
    axes[1,0].plot(steps,[r["student_command"]*45 for r in observed],label="lin4 executed turn",alpha=.8)
    axes[1,0].plot(steps,[r["teacher_command_at_student_state"]*45 for r in observed],label="Teacher at same lin4 states",alpha=.7)
    axes[1,0].set(xlim=(max(1,closest-35),min(500,closest+55)),title="Steering around the near miss",xlabel="Movement step",ylabel="Turn (degrees)")
    axes[1,0].legend(fontsize=8)
    for key,label in [("source_command","Source NN"),("trained_with_recorded_memory","Trained: source recorded memory"),("trained_with_carried_memory","Trained: own carried memory")]:
        axes[1,1].plot([r["step"] for r in memory_rows],[r[key]*45 for r in memory_rows],label=label,alpha=.8)
    axes[1,1].set(title="Memory probe: same forced source observations",xlabel="Source movement step (commands NOT executed)",ylabel="Proposed turn (degrees)")
    axes[1,1].legend(fontsize=7)
    for name in ["source_nn","lin4_nn"]:
        speed = routes[name][m][s]["mode_efficiency"][1:]
        axes[1,2].plot(range(1,len(speed)+1),speed,label=labels[name],color=colors[name],alpha=.7)
    axes[1,2].set(title="Speeds on the actual NN paths",xlabel="Movement step",ylabel="Speed factor",ylim=(0,1.02))
    axes[1,2].legend(fontsize=8)
    for ax in [axes[0,2],*axes[1]]:
        ax.grid(alpha=.2)
    fig.suptitle(f"Map {m+1}, Scenario {s+1}: inspect one lost lin4 collection; no training or mask changes")
    fig.savefig(output / "lost_lin4_collection.png",dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map",type=int,choices=range(1,7),default=3)
    parser.add_argument("--scenario",type=int,choices=range(1,6),default=5)
    args = parser.parse_args()
    started = perf_counter()
    torch.set_num_threads(1)
    m,s = args.map-1,args.scenario-1
    source = np.load(SOURCE / "starting_candidate.npy",allow_pickle=False)
    trained = np.load(TRAINED / "candidate.npy",allow_pickle=False)
    settings = json.loads((TRAINED / "settings.json").read_text())
    identity = original.identity(source)
    assert all(identity[k] == settings[k] for k in identity), "Source/environment differs"
    assert np.array_equal(source[:484],trained[:484]) and np.array_equal(source[-7:],trained[-7:])
    old_routes = json.loads((original.SOURCE / "network/mask_2/network_routes.json").read_text())
    new_routes = json.loads((TRAINED / "network_routes.json").read_text())
    old_score = saved_score(original.SOURCE / "network/mask_2/network.csv",m,s)
    new_score = saved_score(TRAINED / "network.csv",m,s)
    assert old_score["collected"] and not new_score["collected"], "Choose a lost collection"
    target = SCENARIO_POSITIONS[m][s][2:4].numpy()
    output = TEACHER_RESULTS / ("lin4_lost_collection_"+datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%fZ"))
    output.mkdir(parents=True)
    print("Results:",output,flush=True)
    metrics = {"source_nn":{**old_score,**describe(old_routes[m][s],target)},
               "lin4_nn":{**new_score,**describe(new_routes[m][s],target)}}
    print("Observing the trained NN on its saved failed journey; teacher advice is not applied...",flush=True)
    rows,arrays,snapshots,record = observe_student(trained,m,s,new_routes[m][s],new_score)
    write_csv(output / "lin4_vs_teacher.csv",rows)
    np.savez_compressed(output / "observed_examples.npz",**arrays)
    memory_rows,memory_summary = fixed_path_memory_probe(source,trained,m,s)
    write_csv(output / "fixed_path_memory_probe.csv",memory_rows)
    # Start immediately after the nearest saved endpoint: the physical state
    # and actual recurrent memory before takeover must match the failed NN.
    step = min(metrics["lin4_nn"]["closest_after_step"]+1,len(rows))
    teacher_name = f"teacher_from_{step}"
    print(f"Teacher takeover from the identical failed-NN state before movement {step}...",flush=True)
    recovered,recovered_record = takeover(trained,m,s,step,snapshots,arrays)
    metrics[teacher_name] = recovered
    save_json(output / "progress.json", {"metrics": metrics, "memory_probe": memory_summary})
    save_json(output / "teacher_recovery_routes.json",recovered_record.data)
    routes = {"source_nn":old_routes,"lin4_nn":record.data,teacher_name:recovered_record.data}
    plot(output,m,s,routes,metrics,rows,memory_rows,teacher_name)
    summary = {"map":m+1,"scenario":s+1,"metrics":metrics,"memory_probe":memory_summary,
               "teacher_takeover_step":step,"source_identity":identity,
               "trained_candidate_fingerprint":original.fingerprint(trained),
               "verification":{"observed_failed_NN_route_matches_all_cached_fields_exactly":True,
                               "teacher_takeover_prefix_state_and_memory_exact":True,
                               "no_parameter_or_mask_changes":True},
               "note":"One known lost case. Teacher steering recovery is an external override, not a trained-NN result. "
                      "Memory probe holds source physical observations fixed and does not execute its proposed commands. "
                      "It cannot prove the cause of the actual failed journey or generalize to all cases.",
               "seconds":perf_counter()-started}
    save_json(output / "summary.json",summary)
    print(json.dumps(summary,indent=2),flush=True)
    print("Plot:",output / "lost_lin4_collection.png",flush=True)


if __name__ == "__main__":
    main()
