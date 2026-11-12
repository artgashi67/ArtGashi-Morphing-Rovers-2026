"""One round of final-approach own-journey aggregation for lin4 and steering.

Collect teacher recommendations within 44 units, without applying them. Compare
old-only continuation with a 50/50 old/new loss from identical starting weights.
Both use 100 additional Adam updates, LR .0001, and the same 1,681 parameters.
"""

import argparse
import copy
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_lin4_steering as lin4
import train_four_step_steering as original
from compare_all_mask_blends import fingerprint, read_scores, run_checkpointed
from terrain_lookahead_teacher import choose_turn
from train_predictive_all_scenarios import scenario_score
from morphing_udp import MAX_DV, Record, Rover, SCENARIO_POSITIONS, udp

PARENT = original.PREDICTIVE_RESULTS / "lin4_steering_20261110_173335_030654Z"
REUSED_DIAGNOSTIC = original.TEACHER_RESULTS / "lin4_lost_collection_20261110_174031_599302Z"
NEAR_DISTANCE = 4 * MAX_DV
KEYS = ("hidden_inputs", "recurrence", "features", "targets", "commands", "morph_requests")


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, default=lambda value:value.item()), encoding="utf-8")


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def batch_weights(case_ids):
    """Equal contribution per represented scenario, then equal per step in it."""
    cases, counts = np.unique(case_ids, return_counts=True)
    result = np.empty(len(case_ids), dtype=np.float32)
    for case, count in zip(cases, counts):
        result[case_ids == case] = 1 / (len(cases)*count)
    assert abs(float(result.sum())-1) < 1e-6
    return torch.from_numpy(result)


def collect_case(candidate, m, s, expected_route, expected_score, reused):
    rover, record = Rover(candidate.copy()), Record()
    target = SCENARIO_POSITIONS[m][s][2:4].numpy()
    values = {key:[] for key in KEYS}
    rows, captured = [], []
    def before_lin4(module, inputs):
        captured[:] = [inputs[0].detach().clone()]
    def append(controller, state_inputs, result, advice, distance, step):
        mode, steering, features = result
        with torch.no_grad():
            rec = controller.recurr(state_inputs[2].reshape(1,40))
        values["hidden_inputs"].append(captured[0].reshape(40).numpy().copy())
        values["recurrence"].append(rec.reshape(40).numpy().copy())
        values["features"].append(features.reshape(40).numpy().copy())
        values["targets"].append(advice)
        values["commands"].append(float(steering.item()))
        values["morph_requests"].append(bool(mode.item()>0))
        rows.append({"map":m+1,"scenario":s+1,"movement_step":step,
                     "distance_before":distance,"teacher_target":advice,
                     "student_command":float(steering.item()),"morph_requested":bool(mode.item()>0)})
    pre = rover.Control.lin4.register_forward_pre_hook(before_lin4)
    try:
        if reused:
            observations = read_csv(REUSED_DIAGNOSTIC / "lin4_vs_teacher.csv")
            with np.load(REUSED_DIAGNOSTIC / "observed_examples.npz", allow_pickle=False) as saved:
                states, memories, features = saved["states"].copy(),saved["input_memories"].copy(),saved["features"].copy()
                commands, targets = saved["student_commands"].copy(),saved["teacher_targets"].copy()
            assert len(observations) == len(expected_route["x"])-1
            for i, row in enumerate(observations):
                if float(row["distance_before"]) > NEAR_DISTANCE:
                    continue
                position = np.array([float(row["x"]),float(row["y"])])
                landscape,_ = udp.env.extract_local_view(position,np.radians(float(row["heading_degrees"])),m)
                inputs = (landscape,torch.from_numpy(states[i]),torch.from_numpy(memories[i]))
                with torch.no_grad(): result = rover.Control(*inputs)
                assert torch.allclose(result[2].flatten(),torch.from_numpy(features[i]),rtol=0,atol=1e-5)
                assert abs(float(result[1].item())-float(commands[i])) < 2e-6
                append(rover.Control,inputs,result,float(targets[i]),float(row["distance_before"]),i+1)
        else:
            calls = 0
            def observe(controller, inputs, result):
                nonlocal calls
                calls += 1
                distance = float(np.linalg.norm(target-rover.position.numpy()))
                if distance <= NEAR_DISTANCE:
                    position = rover.position.detach().clone()
                    heading,mode,cooldown = float(rover.angle),rover.current_mode,rover.cooldown
                    advice = choose_turn(rover,inputs[0],target,m,bool(result[0].item()>0),4)
                    assert torch.equal(rover.position,position)
                    assert (float(rover.angle),rover.current_mode,rover.cooldown)==(heading,mode,cooldown)
                    append(controller,inputs,result,advice,distance,calls)
                # None: advice is a label and does not replace executed steering.
            handle = rover.Control.register_forward_hook(observe)
            try:
                with torch.no_grad(): result = udp.run_single_scenario(rover,m,s,record)
            finally:
                handle.remove()
            for field in expected_route:
                assert np.array_equal(record[m][s][field],expected_route[field]),field
            assert abs(scenario_score(result)-expected_score["fitness"]) < 2e-6
            assert (float(result[0])==0) == expected_score["collected"]
    finally:
        pre.remove()
    arrays = {key:np.asarray(items,dtype=np.bool_ if key=="morph_requests" else np.float32) for key,items in values.items()}
    assert len(rows)>0 and arrays["hidden_inputs"].shape == arrays["recurrence"].shape == arrays["features"].shape == (len(rows),40)
    return arrays,rows


def collect(candidate, output):
    expected_scores = read_scores(PARENT / "network.csv")
    routes = json.loads((PARENT / "network_routes.json").read_text())
    diagnostic = json.loads((REUSED_DIAGNOSTIC / "summary.json").read_text())
    assert diagnostic["trained_candidate_fingerprint"] == fingerprint(candidate)
    reference_identity = original.identity(np.load(lin4.REFERENCE / "starting_candidate.npy",allow_pickle=False))
    assert diagnostic["source_identity"] == reference_identity
    assert diagnostic["verification"]["observed_failed_NN_route_matches_all_cached_fields_exactly"]
    grouped = {key:[] for key in KEYS}; groups=[]; provenance=[]
    for expected in expected_scores:
        m,s = expected["map"]-1,expected["scenario"]-1
        route = routes[m][s]
        target = SCENARIO_POSITIONS[m][s][2:4].numpy()
        positions = np.column_stack([route["x"][:-1],route["y"][:-1]])
        eligible = np.linalg.norm(positions-target,axis=1) <= NEAR_DISTANCE
        count = int(eligible.sum())
        folder = output / "cases" / f"map_{m+1}_scenario_{s+1}"
        folder.mkdir(parents=True,exist_ok=True)
        metadata = folder / "case.json"
        if count == 0:
            source = "cached_route_has_no_eligible_steps"
            arrays = None
        elif metadata.exists():
            info = json.loads(metadata.read_text())
            assert info["examples"] == count and info["collector_fingerprint"] == fingerprint(candidate)
            with np.load(folder / "near_examples.npz",allow_pickle=False) as saved:
                arrays = {key:saved[key].copy() for key in saved.files}
            source = info["source"]
        else:
            reused = (m,s)==(2,4)
            print(f"Collecting Map {m+1}, Scenario {s+1}: {count} near-sample states" + ("; reusing diagnostic labels" if reused else ""),flush=True)
            arrays,rows = collect_case(candidate,m,s,route,expected,reused)
            assert len(rows) == count
            original.write_csv(folder / "observations.csv",rows)
            np.savez_compressed(folder / "near_examples.npz",**arrays)
            source = "verified_near_miss_diagnostic" if reused else "observed_collector_journey"
        if arrays is not None:
            assert len(arrays["targets"]) == count and all(np.isfinite(a).all() for a in arrays.values())
            for key in KEYS: grouped[key].append(arrays[key])
            groups.append(np.full(count,m*5+s,dtype=np.int64))
        info = {"map":m+1,"scenario":s+1,"examples":count,"source":source,"collector_fingerprint":fingerprint(candidate)}
        save_json(metadata,info);provenance.append(info)
        print(f"Collection {len(provenance)}/30 | {count} examples | {source}",flush=True)
    result = {key:np.concatenate(parts) for key,parts in grouped.items()}
    result["case_ids"] = np.concatenate(groups)
    np.savez_compressed(output / "near_examples.npz",**result)
    original.write_csv(output / "collection.csv",provenance)
    return result,provenance


def train(candidate, old, new, mixture, folder):
    controller = Rover(candidate.copy()).Control
    hidden = copy.deepcopy(controller.lin4).requires_grad_(True)
    weight = torch.nn.Parameter(controller.output.weight[1].detach().clone())
    bias = torch.nn.Parameter(controller.output.bias[1].detach().clone())
    parameters = [*hidden.parameters(),weight,bias]
    assert sum(p.numel() for p in parameters)==1681
    optimizer = torch.optim.Adam(parameters,lr=.0001)
    def tensors(data):
        return (torch.from_numpy(data["hidden_inputs"]),torch.from_numpy(data["recurrence"]),
                torch.from_numpy(data["targets"]),batch_weights(data["case_ids"]))
    old_x,old_rec,old_y,old_weights = tensors(old)
    new_x,new_rec,new_y,new_weights = tensors(new)
    old_features = controller.activation5(controller.lin4(old_x)+old_rec)
    old_requests = (controller.output(old_features)[:,0]>0).detach()
    new_requests = torch.from_numpy(new["morph_requests"])
    with torch.no_grad():
        collector_features = controller.activation5(controller.lin4(new_x)+new_rec)
        initial_error = float((collector_features-torch.from_numpy(new["features"])).abs().max())
        assert initial_error<1e-4
        assert torch.equal(controller.output(collector_features)[:,0]>0,new_requests)
    history=[]
    for epoch in range(101):
        old_features = controller.activation5(hidden(old_x)+old_rec)
        new_features = controller.activation5(hidden(new_x)+new_rec)
        old_raw = F.linear(old_features,weight.unsqueeze(0),bias.reshape(1)).flatten()
        new_raw = F.linear(new_features,weight.unsqueeze(0),bias.reshape(1)).flatten()
        old_loss = ((old_raw-old_y).square()*old_weights).sum()
        new_loss = ((new_raw-new_y).square()*new_weights).sum()
        loss = .5*old_loss+.5*new_loss if mixture else old_loss
        if epoch%5==0:
            with torch.no_grad():
                old_metrics = original.metrics(weight,bias,old_features,old_y,old_weights)
                new_metrics = original.metrics(weight,bias,new_features,new_y,new_weights)
                old_sign_changes = int(((controller.output(old_features)[:,0]>0)!=old_requests).sum())
                new_sign_changes = int(((controller.output(new_features)[:,0]>0)!=new_requests).sum())
            measured = {"epoch":epoch,"training_objective":float(loss.detach()),
                        **{f"old_{k}":v for k,v in old_metrics.items()},**{f"near_{k}":v for k,v in new_metrics.items()},
                        "old_morph_request_sign_changes":old_sign_changes,"near_morph_request_sign_changes":new_sign_changes}
            history.append(measured)
            print(f"{folder.name} update {epoch}: old MSE {old_metrics['raw_mse']:.6f}; near MSE {new_metrics['raw_mse']:.6f}",flush=True)
        if epoch==100: break
        optimizer.zero_grad();loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in parameters)
        optimizer.step()
        with torch.no_grad():
            for p in parameters: p.clamp_(-100,100)
    assert old_sign_changes == new_sign_changes == 0,"Changed teacher conditioning; relabel before continuing"
    trial = lin4.export(candidate,hidden,weight,bias)
    folder.mkdir(exist_ok=True)
    path = folder / "candidate.npy"
    if path.exists(): assert np.array_equal(np.load(path,allow_pickle=False),trial)
    else: np.save(path,trial)
    original.write_csv(folder / "training_history.csv",history)
    save_json(folder / "fit.json",{**history[-1],"maximum_initial_near_feature_error":initial_error})
    return trial


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--resume",type=Path)
    parser.add_argument("--collect-only",action="store_true")
    args=parser.parse_args()
    if args.output and args.resume: parser.error("Use --output or --resume")
    started=perf_counter();torch.set_num_threads(1)
    collector=np.load(PARENT / "candidate.npy",allow_pickle=False)
    source=np.load(lin4.REFERENCE / "starting_candidate.npy",allow_pickle=False)
    parent_settings=json.loads((PARENT / "settings.json").read_text())
    identity=original.identity(source)
    assert all(parent_settings[k]==identity[k] for k in identity),"Reference source/environment changed"
    old_file=PARENT / "lin4_examples.npz"
    settings={**identity,"collector_fingerprint":fingerprint(collector),"near_distance":NEAR_DISTANCE,
              "old_loss_share":.5,"new_loss_share":.5,"additional_updates":100,"learning_rate":.0001,
              "old_examples_sha256":hashlib.sha256(old_file.read_bytes()).hexdigest(),
              "runner_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "methods":["old_only_continuation","near_sample_mixture"]}
    output=args.resume or args.output or original.PREDICTIVE_RESULTS / ("near_sample_journeys_"+datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%fZ"))
    if args.resume: assert json.loads((output / "settings.json").read_text())==settings
    else:
        output.mkdir(parents=True,exist_ok=False);save_json(output / "settings.json",settings)
    print("Results:",output,flush=True)
    new,provenance=collect(collector,output)
    save_json(output / "collection_summary.json",{"near_examples":len(new["targets"]),"near_cases":int(len(np.unique(new["case_ids"]))),
              "threshold":NEAR_DISTANCE,"cases":provenance,"teacher":"four-step; labels only, no steering override"})
    if args.collect_only: return
    with np.load(old_file,allow_pickle=False) as saved: old={key:saved[key].copy() for key in saved.files}
    candidates={}
    for name,mixture in [("old_only_continuation",False),("near_sample_mixture",True)]:
        candidates[name]=train(collector,old,new,mixture,output / name)
    controls={
        "fitness_incumbent":(source,read_scores(original.SOURCE / "network/mask_2/network.csv")),
        "collection_incumbent":(np.load(lin4.REFERENCE / "epoch_100/candidate.npy",allow_pickle=False),read_scores(lin4.REFERENCE / "epoch_100/network.csv")),
        "lin4_collector":(collector,read_scores(PARENT / "network.csv")),
    }
    cases=[(m,s) for m in range(6) for s in range(5)]
    def run_nn(rover,m,s,record,unused):
        with torch.no_grad(): return udp.run_single_scenario(rover,m,s,record)
    for name,candidate in candidates.items():
        print("Evaluating",name,"on all 30 NN journeys...",flush=True)
        rows=run_checkpointed(np.load(output/name/"candidate.npy",allow_pickle=False),output/name,cases,scenario_runner=run_nn,result_prefix="network")
        controls[name]=(candidate,rows)
    results=[];comparisons=[]
    for name,(candidate,rows) in controls.items():
        assert len(rows)==30 and [(r['map']-1,r['scenario']-1) for r in rows]==cases
        results.append({"method":name,"fitness":float(np.mean([r['fitness'] for r in rows])),"collected":sum(r['collected'] for r in rows),
                        "candidate_fingerprint":fingerprint(candidate),"scores_reused":name not in candidates})
        for old_row,row in zip(controls['lin4_collector'][1],rows):
            comparisons.append({"method":name,**row,"fitness_change_from_collector":row['fitness']-old_row['fitness']})
    winner=min(results,key=lambda r:r['fitness']);collection_winner=max(results,key=lambda r:(r['collected'],-r['fitness']))
    np.save(output/'best_candidate.npy',controls[winner['method']][0])
    np.save(output/'best_collection_candidate.npy',controls[collection_winner['method']][0])
    original.write_csv(output/'comparison.csv',results);original.write_csv(output/'scenario_comparison.csv',comparisons)
    summary={"complete":True,"results":results,"fitness_winner":winner['method'],"collection_winner":collection_winner['method'],
             "old_examples":len(old['targets']),"near_examples":len(new['targets']),"near_cases":int(len(np.unique(new['case_ids']))),
             "minutes_this_invocation":(perf_counter()-started)/60,
             "note":"One additional training round from the failed lin4 candidate. Compare equal-update old-only and 50/50 mixture. "
                    "Fixed recorded memory inputs, not backpropagation through time; actual evaluation generates new memory. "
                    "Known-case training and selection, not unseen-map validation. Teacher advice is never executed during collection or NN evaluation."}
    save_json(output/'summary.json',summary);print(json.dumps(summary,indent=2),flush=True)
    if sys.platform=='win32':
        import winsound
        winsound.MessageBeep()


if __name__=='__main__': main()
