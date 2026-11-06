"""Inspect a lost NN collection and test teacher steering at identical states.

Default: Map 1, Scenario 2, previous 19-collection checkpoint versus the newer
fitness checkpoint. No training or design changes. Teacher recommendations
observe the NN route without steering it, followed by focused takeover controls.
"""

import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

SEARCHES = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SEARCHES), str(SEARCHES / "predictive")]
from _paths import MASK_RESULTS, TEACHER_RESULTS
from terrain_lookahead_teacher import choose_turn
from train_predictive_all_scenarios import scenario_score
from morphing_udp import (MAX_DA, MAX_DV, SAMPLE_RADIUS, Record, Rover,
                          SCENARIO_POSITIONS, minimal_angle_diff, udp)

PREVIOUS = MASK_RESULTS / "mask2_lookahead_updates_20261105_171752_582126Z"
CURRENT = MASK_RESULTS / "mask_coverage_20261106_133215_245804Z"


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def saved_score(path, m, s):
    with path.open(newline="", encoding="utf-8") as handle:
        return next({"fitness": float(r["fitness"]), "collected": r["collected"] == "True"}
                    for r in csv.DictReader(handle) if int(r["map"]) == m+1 and int(r["scenario"]) == s+1)


def describe(route, target):
    position = np.column_stack([route["x"], route["y"]])
    distance = np.linalg.norm(position-target, axis=1)
    segment = np.diff(position, axis=0)
    projection = np.clip(np.sum((target-position[:-1])*segment, axis=1)
                         / np.maximum(np.sum(segment**2, axis=1), 1e-20), 0, 1)
    segment_distance = np.linalg.norm(position[:-1]+projection[:,None]*segment-target, axis=1)
    skipped = (segment_distance <= SAMPLE_RADIUS) & (distance[1:] > SAMPLE_RADIUS)
    return {"movement_steps": len(position)-1, "closest_endpoint_distance": float(distance.min()),
            "closest_after_step": int(distance.argmin()), "final_distance": float(distance[-1]),
            "path_length": float(np.linalg.norm(segment, axis=1).sum()),
            "mean_speed_factor": float(np.mean(route["mode_efficiency"][1:])),
            "segments_crossing_collection_radius_without_endpoint_collection": int(skipped.sum())}


def observe_student(candidate, m, s, expected_route, expected_score):
    """Record teacher advice without changing any of the student's actions."""
    rover, record = Rover(candidate.copy()), Record()
    target = SCENARIO_POSITIONS[m][s][2:4].numpy()
    rows, features, states, memories, snapshots = [], [], [], [], []

    def observe(controller, inputs, output):
        mode_command, steering, new_memory = output
        position = rover.position.detach().clone()
        heading, mode, cooldown = float(rover.angle), int(rover.current_mode), int(rover.cooldown)
        advice = choose_turn(rover, inputs[0], target, m, bool(mode_command.item() > 0), 4)
        assert torch.equal(position, rover.position)
        assert heading == float(rover.angle) and mode == rover.current_mode and cooldown == rover.cooldown
        command = float(steering.item())
        _, patch = udp.env.extract_local_view(position, heading, m)
        speed = float(rover.velocity_calculation(patch))
        displacement = MAX_DV*speed*np.array([np.cos(heading), np.sin(heading)])
        remaining = target-position.numpy()-displacement
        bearing_after_move = float(np.arctan2(remaining[1], remaining[0]))
        student_heading = heading+MAX_DA*command
        teacher_heading = heading+MAX_DA*advice
        row = {"step": len(rows)+1, "x": float(position[0]), "y": float(position[1]),
               "heading_degrees": float(np.degrees(heading)), "mode": mode, "cooldown": cooldown,
               "speed_factor": speed, "distance_before": float(np.linalg.norm(target-position.numpy())),
               "student_command": command, "teacher_command_at_student_state": advice,
               "command_difference_degrees": float((command-advice)*45),
               "student_heading_error_after_move_degrees": float(np.degrees(abs(minimal_angle_diff(bearing_after_move,student_heading)))),
               "teacher_heading_error_after_same_move_degrees": float(np.degrees(abs(minimal_angle_diff(bearing_after_move,teacher_heading)))),
               "morph_requested": bool(mode_command.item() > 0)}
        rows.append(row)
        features.append(new_memory.detach().reshape(-1).cpu().numpy().copy())
        states.append(inputs[1].detach().reshape(-1).cpu().numpy().copy())
        memories.append(inputs[2].detach().reshape(-1).cpu().numpy().copy())
        snapshots.append({"position": position.numpy().copy(), "heading": heading,
                          "mode": mode, "cooldown": cooldown})
        # Returning None is essential: these recommendations do NOT drive the NN.

    handle = rover.Control.register_forward_hook(observe)
    try:
        with torch.no_grad():
            result = udp.run_single_scenario(rover,m,s,record)
    finally:
        handle.remove()
    route = record[m][s]
    for field in ["x","y","mode","direction","mode_efficiency"]:
        assert np.array_equal(route[field],expected_route[field]), f"Observer altered {field}"
    assert abs(scenario_score(result)-expected_score["fitness"]) < 1e-6
    assert (float(result[0]) == 0) == expected_score["collected"]
    arrays = {"features": np.stack(features), "states": np.stack(states), "input_memories": np.stack(memories),
              "teacher_targets": np.array([r["teacher_command_at_student_state"] for r in rows],dtype=np.float32),
              "student_commands": np.array([r["student_command"] for r in rows],dtype=np.float32)}
    with torch.no_grad():
        reconstructed = rover.Control.output(torch.from_numpy(arrays["features"]))[:,1].clamp(-1,1).numpy()
    assert np.allclose(reconstructed,arrays["student_commands"],rtol=0,atol=2e-6), "Misaligned feature/command examples"
    return rows, arrays, snapshots, record


def takeover(candidate, m, s, start_step, snapshots, arrays):
    """Replay NN prefix, verify identical state, then let the teacher steer."""
    rover, record = Rover(candidate.copy()), Record()
    target = SCENARIO_POSITIONS[m][s][2:4].numpy()
    counter, verified, overrides = 0, False, 0

    def steer(controller, inputs, output):
        nonlocal counter, verified, overrides
        counter += 1
        if counter < start_step:
            return None
        if counter == start_step:
            expected = snapshots[counter-1]
            assert np.array_equal(rover.position.numpy(),expected["position"])
            assert float(rover.angle) == expected["heading"]
            assert rover.current_mode == expected["mode"] and rover.cooldown == expected["cooldown"]
            assert np.array_equal(inputs[1].reshape(-1).numpy(),arrays["states"][counter-1])
            assert np.array_equal(inputs[2].reshape(-1).numpy(),arrays["input_memories"][counter-1])
            verified = True
        mode_command, steering, memory = output
        command = choose_turn(rover,inputs[0],target,m,bool(mode_command.item() > 0),4)
        overrides += 1
        return mode_command,torch.full_like(steering,command),memory

    handle = rover.Control.register_forward_hook(steer)
    try:
        with torch.no_grad():
            result = udp.run_single_scenario(rover,m,s,record)
    finally:
        handle.remove()
    assert verified and overrides > 0
    route = record[m][s]
    metrics = {"teacher_starts_at_movement_step": start_step, "fitness": scenario_score(result),
               "collected": float(result[0]) == 0, "identical_prefix_state_and_memory_verified": verified,
               "teacher_controlled_steps": overrides, **describe(route,target)}
    return metrics, record


def plot_results(output, m, s, routes, metrics, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    target = SCENARIO_POSITIONS[m][s][2:4].numpy()
    fig,axes = plt.subplots(2,2,figsize=(15,9),layout="constrained")
    colors = {"previous_nn":"grey","current_nn":"tab:blue","teacher_from_1":"tab:green",
              "teacher_from_250":"tab:purple","teacher_from_400":"tab:orange"}
    udp._plot_trajectory_of_single_scenario(m,s,axes[0,0],routes["current_nn"])
    axes[0,0].lines[0].set_visible(False)
    for name,record in routes.items():
        route=record[m][s]
        color=colors.get(name)
        label=name.replace('_',' ')
        axes[0,0].plot(route["x"],route["y"],label=label,color=color,linewidth=1.3)
        position=np.column_stack([route["x"],route["y"]])
        axes[0,1].plot(np.arange(len(position)),np.linalg.norm(position-target,axis=1),label=label,color=color)
    axes[0,0].set_title("Actual routes: fixed masks and weights in teacher controls")
    axes[0,0].legend(fontsize=8)
    axes[0,1].axhline(SAMPLE_RADIUS,color='black',linestyle='--',label='Collection radius')
    axes[0,1].set(title="Distance to sample",xlabel="Completed movement steps",ylabel="Distance")
    axes[0,1].legend(fontsize=8)
    steps=[r["step"] for r in rows]
    axes[1,0].plot(steps,[r["student_command"]*45 for r in rows],label="Actual NN turn",alpha=.8)
    axes[1,0].plot(steps,[r["teacher_command_at_student_state"]*45 for r in rows],label="Teacher at the SAME NN states",alpha=.65)
    axes[1,0].set(title="Recommendations observed along the unchanged NN route",xlabel="Movement step",ylabel="Turn (degrees)")
    axes[1,0].legend(fontsize=8)
    for name in ["previous_nn","current_nn"]:
        route=routes[name][m][s]
        axes[1,1].plot(np.arange(1,len(route['x'])),route['mode_efficiency'][1:],color=colors[name],label=name.replace('_',' '),alpha=.8)
    axes[1,1].set(title="Actual speed on the old and new NN routes",xlabel="Movement step",ylabel="Speed factor",ylim=(0,1.05))
    axes[1,1].legend(fontsize=8)
    for ax in [axes[0,1],axes[1,0],axes[1,1]]: ax.grid(alpha=.2)
    fig.suptitle(f"Map {m+1}, Scenario {s+1}: lost collection and teacher takeover checks\n"
                 "Teacher controls change steering only; the 500-step deadline is unchanged")
    fig.savefig(output/"lost_sample_diagnostic.png",dpi=140)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map",type=int,choices=range(1,7),default=1)
    parser.add_argument("--scenario",type=int,choices=range(1,6),default=2)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--takeover-steps",type=int,nargs='+',default=[1,250,400])
    args=parser.parse_args()
    if any(not 1<=x<=500 for x in args.takeover_steps): parser.error("Takeovers must start at steps 1 to 500.")
    start=perf_counter()
    torch.set_num_threads(1)
    source=json.loads((CURRENT/"network_summary.json").read_text())
    if (source['torch_version'],source['numpy_version'])!=(str(torch.__version__),np.__version__):
        raise ValueError("Use the saved NN study's original library versions.")
    m,s=args.map-1,args.scenario-1
    candidate=np.load(CURRENT/"best_network_candidate.npy",allow_pickle=False)
    previous=np.load(PREVIOUS/"best_network_candidate.npy",allow_pickle=False)
    current_routes=json.loads((CURRENT/"network/mask_2/network_routes.json").read_text())
    previous_routes=json.loads((PREVIOUS/"mask_network_routes.json").read_text())
    old_score=saved_score(PREVIOUS/"mask_network.csv",m,s)
    new_score=saved_score(CURRENT/"network/mask_2/network.csv",m,s)
    output=args.output or TEACHER_RESULTS/("lost_sample_"+datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%fZ"))
    output.mkdir(parents=True,exist_ok=False)
    print("Results:",output,flush=True)
    print("Observing NN actions and teacher advice without overriding the NN...",flush=True)
    rows,arrays,snapshots,observed=observe_student(candidate,m,s,current_routes[m][s],new_score)
    np.save(output/"current_candidate.npy",candidate)
    np.save(output/"previous_candidate.npy",previous)
    write_csv(output/"student_vs_teacher.csv",rows)
    np.savez_compressed(output/"observed_examples.npz",**arrays)
    target=SCENARIO_POSITIONS[m][s][2:4].numpy()
    metrics={"previous_nn":{**old_score,**describe(previous_routes[m][s],target)},
             "current_nn":{**new_score,**describe(observed[m][s],target)}}
    routes={"previous_nn":previous_routes,"current_nn":observed.data}
    for step in sorted(set(args.takeover_steps)):
        if step > len(rows):
            print(f"Skip takeover {step}: this NN journey ended earlier.",flush=True)
            continue
        name=f"teacher_from_{step}"
        print(f"Teacher takes over before movement step {step}...",flush=True)
        result,record=takeover(candidate,m,s,step,snapshots,arrays)
        metrics[name]=result
        routes[name]=record.data
        (output/f"{name}_routes.json").write_text(json.dumps(record.data,default=lambda v:v.item()),encoding='utf-8')
        print(f"{name}: fitness {result['fitness']:.6f} | collected {result['collected']} | "
              f"steps {result['movement_steps']} | final distance {result['final_distance']:.3f}",flush=True)
        (output/"progress.json").write_text(json.dumps(metrics,indent=2),encoding='utf-8')
    errors=(arrays['student_commands']-arrays['teacher_targets']).astype(float)
    summary={"map":m+1,"scenario":s+1,"metrics":metrics,"observed_controller_calls":len(rows),
             "command_mse_at_student_states":float(np.mean(errors**2)),
             "turn_mae_degrees_at_student_states":float(np.mean(abs(errors))*45),
             "states_with_turn_disagreement_above_22_5_degrees":int((abs(errors)>.5).sum()),
             "current_candidate_sha256":hashlib.sha256(np.asarray(candidate,dtype='<f8').tobytes()).hexdigest(),
             "verification":{"observer_preserves_all_cached_NN_route_fields_exactly":True,
                             "observer_preserves_cached_score":True,"takeover_prefix_state_and_memory_verified":True,
                             "recorded_features_reproduce_NN_commands":True,
                             "masks_and_weights_unchanged":np.array_equal(candidate,np.asarray(Rover(candidate.copy()).chromosome))},
             "torch_version":str(torch.__version__),"numpy_version":np.__version__,
             "note":"One known lost-collection scenario. Teacher labels are observations at NN states; "
                    "they are not applied in the observed NN run. Takeovers use the same current candidate, "
                    "mode-request policy, recurrent update, movement physics and total deadline. "
                    "External steering override only: no training, no exported-controller improvement, "
                    "and no all-scenario validation. Teacher disagreement alone does not prove superiority."}
    plot_results(output,m,s,routes,metrics,rows)
    summary['seconds']=perf_counter()-start
    (output/"summary.json").write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(f"NN closest/final distance: {metrics['current_nn']['final_distance']:.3f}; "
          f"mean NN/teacher turn disagreement {summary['turn_mae_degrees_at_student_states']:.2f} degrees",flush=True)
    print("Plot:",output/"lost_sample_diagnostic.png",flush=True)
    print(f"Time: {summary['seconds']/60:.2f} minutes",flush=True)
    if sys.platform=='win32':
        import winsound
        winsound.MessageBeep()


if __name__=='__main__':
    main()
