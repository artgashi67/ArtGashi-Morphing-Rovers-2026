"""Test learning state representation and recurrent weights as well as steering.

Matched 1,681- versus 5,321-parameter sequence fits: identical source, data,
100 Adam updates, loss, learning rate and truncation. The CNN and lin2 stay
fixed. Cached terrain contributions are exact outputs of the source lin2.
Both exported NNs then drive all 30 scenarios with no teacher overrides.
"""

import argparse
import copy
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
import train_four_step_steering as original
from _paths import ROOT, WORKING_BASELINE, PREDICTIVE_RESULTS
from compare_approach_weighting import INCUMBENTS
from compare_all_mask_blends import fingerprint, read_scores, run_checkpointed
from test_merged_sigmoid_scales import verify_routes
from morphing_udp import Rover, Record, udp

DATA = PREDICTIVE_RESULTS / "approach_weighting_20261112_155222_045021Z"
METHODS = ("lin4_control", "state_memory")
MODULES = ("inp", "lin3", "lin4", "recurr")


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


class Student(torch.nn.Module):
    def __init__(self, controller, broader):
        super().__init__()
        for name in MODULES:
            module = copy.deepcopy(getattr(controller, name))
            module.requires_grad_(broader or name == "lin4")
            setattr(self, name, module)
        self.activation2 = copy.deepcopy(controller.activation2)
        self.activation4 = copy.deepcopy(controller.activation4)
        self.activation5 = copy.deepcopy(controller.activation5)
        self.steering_weight = torch.nn.Parameter(controller.output.weight[1].detach().clone())
        self.steering_bias = torch.nn.Parameter(controller.output.bias[1].detach().clone())
        self.register_buffer("mode_weight", controller.output.weight[0].detach().clone())
        self.register_buffer("mode_bias", controller.output.bias[0].detach().clone())
        self.broader = broader

    def step(self, terrain, state, memory):
        state_features = self.activation2(self.inp(state))
        merged = self.activation4(terrain+self.lin3(state_features))
        memory = self.activation5(self.lin4(merged)+self.recurr(memory))
        raw = F.linear(memory, self.steering_weight.reshape(1, 40), self.steering_bias.reshape(1)).flatten()
        return raw, memory

    def trainable(self):
        return [p for p in self.parameters() if p.requires_grad]


def prepare(source, data, rows, routes, output):
    pieces, checks = [], []
    for case, row in enumerate(rows):
        m, s = divmod(case, 5)
        indices = np.flatnonzero(data["case_ids"] == case)
        folder = output / "inputs" / f"map_{m+1}_scenario_{s+1}"
        folder.mkdir(parents=True, exist_ok=True)
        path, check_path = folder / "terrain.npy", folder / "verification.json"
        expected = {"candidate_fingerprint": fingerprint(source), "map": m+1, "scenario": s+1, "examples": len(indices)}
        if path.exists() and check_path.exists():
            check = json.loads(check_path.read_text())
            assert check["identity"] == expected
            assert hashlib.sha256(path.read_bytes()).hexdigest() == check["terrain_sha256"]
            terrain = np.load(path, allow_pickle=False)
        else:
            rover, record = Rover(source.copy()), Record()
            terrain_values, calls = [], 0
            def capture(module, inputs, value):
                terrain_values.append(value.detach().reshape(40).numpy().copy())
            def verify(controller, inputs, values):
                nonlocal calls
                index = indices[calls]
                assert np.array_equal(inputs[1].detach().reshape(9).numpy(), data["states"][index])
                assert np.array_equal(inputs[2].detach().reshape(40).numpy(), data["input_memories"][index])
                assert np.array_equal(values[2].detach().reshape(40).numpy(), data["features"][index])
                calls += 1
            handles = [rover.Control.lin2.register_forward_hook(capture), rover.Control.register_forward_hook(verify)]
            try:
                with torch.no_grad():
                    result = udp.run_single_scenario(rover, m, s, record)
            finally:
                for handle in handles:
                    handle.remove()
            assert calls == len(indices) == len(terrain_values)
            assert abs(float((1+result[0])*result[1])-row["fitness"]) < 1e-6
            for field in ("x", "y", "direction", "mode", "mode_efficiency"):
                assert np.array_equal(record[m][s][field], routes[m][s][field])
            assert np.array_equal(np.asarray(rover.chromosome), source)
            terrain = np.asarray(terrain_values, dtype=np.float32)
            np.save(path, terrain)
            check = {"identity": expected, "terrain_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                     "source_states_memories_features_and_routes_match_exactly": True}
            save_json(check_path, check)
            print(f"Verified and cached fixed terrain contribution: {case+1}/30", flush=True)
        assert terrain.shape == (len(indices), 40) and np.isfinite(terrain).all()
        pieces.append(terrain); checks.append(check)
    all_terrain = np.concatenate(pieces)
    np.save(output / "terrain_inputs.npy", all_terrain)
    save_json(output / "input_verification.json", checks)
    return all_terrain


def padded(terrain, data):
    counts = np.bincount(data["case_ids"], minlength=30)
    length = int(counts.max())
    batch = {name: torch.zeros(30, length, width) for name,width in (("terrain",40),("states",9),("memories",40),("features",40))}
    batch.update(targets=torch.zeros(30,length), weights=torch.zeros(30,length), valid=torch.zeros(30,length,dtype=torch.bool))
    for case, count in enumerate(counts):
        take = data["case_ids"] == case
        for name, values in (("terrain",terrain),("states",data["states"]),("memories",data["input_memories"]),("features",data["features"])):
            batch[name][case,:count] = torch.from_numpy(values[take])
        batch["targets"][case,:count] = torch.from_numpy(data["targets"][take])
        batch["weights"][case,:count] = 1/(30*int(count))
        batch["valid"][case,:count] = True
        assert not np.any(data["input_memories"][take][0])
    assert torch.allclose(batch["weights"].sum(1), torch.full((30,),1/30))
    assert abs(float(batch["weights"].sum())-1) < 1e-6
    return batch


def run_streams(model, batch, span=16, backward=False):
    """Carry generated memory across each case; detach gradients every block."""
    memory = batch["memories"][:,0].clone()
    raw_parts, feature_parts = [], []
    for first in range(0, batch["targets"].shape[1], span):
        raws, features = [], []
        stop = min(first+span, batch["targets"].shape[1])
        for t in range(first,stop):
            raw, memory = model.step(batch["terrain"][:,t],batch["states"][:,t],memory)
            raws.append(raw); features.append(memory)
        raw = torch.stack(raws,dim=1)
        if backward:
            loss = ((raw-batch["targets"][:,first:stop]).square()*batch["weights"][:,first:stop]).sum()
            loss.backward()
        raw_parts.append(raw.detach())
        feature_parts.append(torch.stack(features,dim=1).detach())
        memory = memory.detach()
    return torch.cat(raw_parts,dim=1), torch.cat(feature_parts,dim=1)


def metrics(model, batch, raw, features):
    error = raw.clamp(-1,1)-batch["targets"]
    mode = F.linear(features,model.mode_weight.reshape(1,40),model.mode_bias.reshape(1)).squeeze(-1)
    old = F.linear(batch["features"],model.mode_weight.reshape(1,40),model.mode_bias.reshape(1)).squeeze(-1)
    return {"raw_mse":float(((raw-batch["targets"]).square()*batch["weights"]).sum()),
            "command_mse":float((error.square()*batch["weights"]).sum()),
            "turn_mae_degrees":float((error.abs()*batch["weights"]).sum())*45,
            "changed_recorded_morph_request_signs":int((((mode>0)!=(old>0))&batch["valid"]).sum())}


def audit_and_probe(controller, batch, output):
    """Separate small-sequence fit; these weights never initialize main training."""
    probe = {key:value[:1,:32].clone() for key,value in batch.items()}
    probe["weights"] = probe["valid"].float()/probe["valid"].sum()
    model = Student(controller,True)
    assert sum(p.numel() for p in model.trainable()) == 5321
    optimizer = torch.optim.Adam(model.trainable(),lr=.001)
    before = {name:p.detach().clone() for name,p in model.named_parameters()}
    with torch.no_grad():
        initial_raw,initial_features = run_streams(model,probe)
        initial = metrics(model,probe,initial_raw,initial_features)
    history, norms, updates = [], None, 0
    for update in range(201):
        with torch.no_grad():
            raw,features = run_streams(model,probe)
            values = metrics(model,probe,raw,features)
        if update in (0,20,50,100,200):
            history.append({"update":update,**values})
        if update >= 20 and values["raw_mse"] < initial["raw_mse"]*.25:
            break
        if update == 200:
            break
        optimizer.zero_grad()
        run_streams(model,probe,backward=True)
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.trainable())
        if norms is None:
            norms = {name:float(p.grad.norm()) for name,p in model.named_parameters() if p.requires_grad}
            assert all(np.isfinite(v) and v>0 for v in norms.values()), norms
        torch.nn.utils.clip_grad_norm_(model.trainable(),1.,error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():
            for p in model.trainable():
                p.clamp_(-100,100)
        updates += 1
    changes = {name:int(torch.count_nonzero(p.detach()!=before[name])) for name,p in model.named_parameters()}
    assert all(value>0 for value in changes.values())
    passed = values["raw_mse"] < initial["raw_mse"]*.5
    result = {"passed":passed,"examples":int(probe["valid"].sum()),"updates":updates,
              "learning_rate":.001,"initial":initial,"final":values,"first_backward_gradient_norms":norms,
              "changed_parameter_counts":changes,"independent_model_discarded_after_probe":True,
              "gate":"All intended gradient tensors finite/nonzero, every trainable tensor changed, and small-sequence raw MSE reduced by at least 50 percent"}
    save_json(output / "small_sequence_probe.json",result)
    original.write_csv(output / "small_sequence_probe_history.csv",history)
    print("Small-sequence gate:",json.dumps(result),flush=True)
    assert passed,"Small-sequence fitting gate failed; inspect before allocating full training/evaluation"
    return result


def export(source, model):
    rover, reference = Rover(source.copy()),Rover(source.copy())
    with torch.no_grad():
        for name in MODULES:
            getattr(rover.Control,name).load_state_dict(getattr(model,name).state_dict())
        rover.Control.output.weight[1].copy_(model.steering_weight)
        rover.Control.output.bias[1].copy_(model.steering_bias)
    old = dict(reference.Control.named_parameters())
    changed = {}
    allowed = set(MODULES if model.broader else ("lin4",))
    for name,p in rover.Control.named_parameters():
        if name in ("output.weight","output.bias"):
            assert torch.equal(p[0],old[name][0])
        elif name.split(".")[0] not in allowed:
            assert torch.equal(p,old[name]),name
        changed[name] = int(torch.count_nonzero(p!=old[name]))
    candidate = np.asarray(rover.chromosome).copy()
    lower,upper = map(np.asarray,udp.get_bounds())
    assert np.isfinite(candidate).all() and np.all(candidate>=lower) and np.all(candidate<=upper)
    assert np.array_equal(candidate[:484],source[:484]) and np.array_equal(candidate[-7:],source[-7:])
    assert np.array_equal(candidate,np.asarray(Rover(candidate.copy()).chromosome))
    return candidate,{k:v for k,v in changed.items() if v}


def train(source, batch, method, output, settings):
    model = Student(Rover(source.copy()).Control,method=="state_memory")
    parameters = model.trainable()
    count = sum(p.numel() for p in parameters)
    assert count == (5321 if model.broader else 1681)
    optimizer = torch.optim.Adam(parameters,lr=settings["learning_rate"])
    history, gradient_norms = [],None
    started = perf_counter()
    for update in range(settings["updates"]+1):
        if update%20 == 0 or update==settings["updates"]:
            with torch.no_grad():
                raw,features = run_streams(model,batch,settings["truncation"])
                values = metrics(model,batch,raw,features)
            assert all(np.isfinite(v) for v in values.values())
            history.append({"update":update,**values})
            print(f"{method}: {update}/{settings['updates']} updates | raw MSE {values['raw_mse']:.6f} | turn MAE {values['turn_mae_degrees']:.2f} degrees | morph sign changes {values['changed_recorded_morph_request_signs']} | {perf_counter()-started:.1f} s",flush=True)
        if update==settings["updates"]:
            break
        optimizer.zero_grad()
        run_streams(model,batch,settings["truncation"],backward=True)
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in parameters)
        if gradient_norms is None:
            gradient_norms = {name:float(p.grad.norm()) for name,p in model.named_parameters() if p.requires_grad}
            assert all(np.isfinite(v) and v>0 for v in gradient_norms.values())
        torch.nn.utils.clip_grad_norm_(parameters,settings["gradient_clip"],error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():
            for p in parameters:
                p.clamp_(-100,100)
    candidate,changed = export(source,model)
    path = output / "candidate.npy"
    if path.exists():
        assert np.array_equal(candidate,np.load(path,allow_pickle=False)),"Training replay differs"
    else:
        np.save(path,candidate)
    candidate = np.load(path,allow_pickle=False)
    restored = Student(Rover(candidate.copy()).Control,model.broader)
    with torch.no_grad():
        restored_raw,_ = run_streams(restored,batch,settings["truncation"])
    assert torch.equal(raw,restored_raw),"Exported model differs"
    fit = {**history[-1],"initial":history[0],"trainable_parameters":count,
           "first_backward_gradient_norms":gradient_norms,"changed_parameters":changed,
           "exported_recorded_stream_predictions_match_exactly":True,"candidate_fingerprint":fingerprint(candidate),
           "training_seconds":perf_counter()-started}
    save_json(output / "fit.json",fit)
    original.write_csv(output / "training_history.csv",history)
    return candidate,fit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--resume",type=Path)
    parser.add_argument("--check-only",action="store_true",help="Prepare and run the small-sequence gate only")
    args = parser.parse_args()
    if args.output and args.resume:
        parser.error("Use --output or --resume")
    start = perf_counter()
    torch.set_num_threads(1);torch.manual_seed(44)
    source = np.load(WORKING_BASELINE,allow_pickle=False)
    identity = original.identity(source)
    prior = json.loads((DATA / "summary.json").read_text())
    assert prior["complete"] and prior["source_identity"]==identity
    data_hash = hashlib.sha256((DATA / "training_examples.npz").read_bytes()).hexdigest()
    assert data_hash==prior["collection"]["dataset_sha256"]
    metadata = json.loads(WORKING_BASELINE.with_suffix(".json").read_text())
    assert hashlib.sha256(WORKING_BASELINE.read_bytes()).hexdigest()==metadata["file_sha256"]
    settings = {"source_identity":identity,"dataset_sha256":data_hash,"methods":list(METHODS),
                "updates":100,"learning_rate":.0001,"gradient_clip":1.,"truncation":16,
                "loss":"raw steering MSE; equal total weight per case; same hybrid labels as experiment 49",
                "parameter_counts":{"lin4_control":1681,"state_memory":5321},
                "broader_scope":["inp","lin3","lin4","recurr","steering output row"],
                "terrain_scope_fixed":["conv","conv2","lin2"],
                "runner_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    output = args.resume or args.output or PREDICTIVE_RESULTS / ("state_memory_steering_"+datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%fZ"))
    if args.resume:
        assert json.loads((output / "settings.json").read_text())==settings
    else:
        output.mkdir(parents=True,exist_ok=False)
        save_json(output / "settings.json",settings)
        np.save(output / "starting_candidate.npy",source)
    print("Results:",output,flush=True)
    with np.load(DATA / "training_examples.npz",allow_pickle=False) as saved:
        data = {k:saved[k].copy() for k in saved.files}
    baseline_rows = read_scores(ROOT / metadata["scores"])
    baseline_routes = json.loads((ROOT / metadata["routes"]).read_text())
    terrain = prepare(source,data,baseline_rows,baseline_routes,output)
    batch = padded(terrain,data)
    controller = Rover(source.copy()).Control
    model = Student(controller,True)
    with torch.no_grad():
        raw,features = model.step(torch.from_numpy(terrain),torch.from_numpy(data["states"]),torch.from_numpy(data["input_memories"]))
        error = float((features-torch.from_numpy(data["features"])).abs().max())
    assert error<1e-4,"Cached terrain/state decomposition differs from native features"
    probe = audit_and_probe(controller,batch,output)
    verification = {"maximum_initial_recorded_feature_error":error,"small_sequence_gate":probe,
                    "morph_command_global_lower_bound_for_tanh_features":float(controller.output.bias[0]-controller.output.weight[0].abs().sum())}
    save_json(output / "verification.json",verification)
    if args.check_only:
        print("Small-sequence and gradient gate passed; no full training or evaluation. Continue with --resume",output,flush=True)
        return
    fits,trained = {},{}
    for method in METHODS:
        folder = output / method;folder.mkdir(exist_ok=True)
        trained[method],fits[method] = train(source,batch,method,folder,settings)
    controls = {"working_0.95":(source,baseline_rows),
                "existing_fitness_winner":(np.load(original.SOURCE / "best_network_candidate.npy",allow_pickle=False),read_scores(original.SOURCE / "network/mask_2/network.csv")),
                "existing_collection_winner":(np.load(INCUMBENTS / "best_collection_candidate.npy",allow_pickle=False),read_scores(INCUMBENTS / "scale_0.9/network.csv"))}
    cases = [(m,s) for m in range(6) for s in range(5)]
    route_checks = {"working_0.95":verify_routes(baseline_rows,ROOT / metadata["routes"])}
    def run_nn(rover,m,s,record,unused):
        with torch.no_grad():
            return udp.run_single_scenario(rover,m,s,record)
    for method,candidate in trained.items():
        folder = output / method
        print(f"Evaluating saved {method} on all 30 actual journeys...",flush=True)
        rows = run_checkpointed(candidate,folder,cases,scenario_runner=run_nn,result_prefix="network")
        route_checks[method] = verify_routes(rows,folder / "network_routes.json")
        controls[method] = (candidate,rows)
    results,case_rows = [],[]
    for name,(candidate,rows) in controls.items():
        assert [(r["map"]-1,r["scenario"]-1) for r in rows]==cases
        results.append({"method":name,"fitness":float(np.mean([r["fitness"] for r in rows])),
                        "collected":int(sum(r["collected"] for r in rows)),"candidate_fingerprint":fingerprint(candidate),
                        "scores_reused":name not in METHODS,"map6_scenario3_collected":rows[27]["collected"]})
        case_rows.extend({"method":name,**r,"difference_from_working":r["fitness"]-a["fitness"]} for a,r in zip(baseline_rows,rows))
    winner = min(results,key=lambda r:r["fitness"])
    collection_winner = max(results,key=lambda r:(r["collected"],-r["fitness"]))
    np.save(output / "best_candidate.npy",controls[winner["method"]][0])
    np.save(output / "best_collection_candidate.npy",controls[collection_winner["method"]][0])
    original.write_csv(output / "comparison.csv",results)
    original.write_csv(output / "scenario_comparison.csv",case_rows)
    summary = {"complete":True,**settings,"fits":fits,"results":results,"fitness_winner":winner["method"],
               "collection_winner":collection_winner["method"],"verification":{**verification,"routes":route_checks},
               "examples":len(data["targets"]),"new_evaluation_journeys":60,"minutes_this_invocation":(perf_counter()-start)/60,
               "note":"Matched sequence training; only trainable scope differs. Terrain observations and rover state inputs follow recorded source routes during fitting; memory is generated by each current model. Gradients are truncated every 16 steps, not passed through simulator physics. Exported NNs drive their own full journeys. Known-scenario evaluation; no unseen-map claim."}
    save_json(output / "summary.json",summary)
    plot(output,results)
    print(json.dumps({k:summary[k] for k in ("results","fitness_winner","collection_winner","minutes_this_invocation")},indent=2),flush=True)
    if sys.platform=="win32":
        import winsound
        winsound.MessageBeep()


def plot(output,results):
    import csv
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(1,2,figsize=(13,5),layout="constrained")
    for method in METHODS:
        with (output / method / "training_history.csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        axes[0].plot([int(r["update"]) for r in rows],[float(r["raw_mse"]) for r in rows],marker="o",label=method)
    axes[0].set(title="Matched sequence fitting",xlabel="Adam updates",ylabel="Weighted raw steering MSE");axes[0].legend()
    selected = [r for r in results if r["method"] in ("working_0.95",*METHODS)]
    labels = ["Working 0.95","lin4 control\n1,681 parameters","State + memory\n5,321 parameters"]
    bars = axes[1].bar(labels,[r["fitness"] for r in selected])
    for bar,row in zip(bars,selected):
        axes[1].text(bar.get_x()+bar.get_width()/2,bar.get_height(),f"{row['fitness']:.3f}\n{row['collected']}/30",ha="center",va="bottom")
    axes[1].axhline(min(r["fitness"] for r in results),color="green",linestyle="--",label="Best saved NN fitness")
    axes[1].set(title="Actual native-network journeys",ylabel="Mean fitness (lower is better)",ylim=(0,max(r["fitness"] for r in selected)*1.25));axes[1].legend()
    fig.savefig(output / "state_memory_comparison.png",dpi=140);plt.close(fig)


if __name__=="__main__":
    main()
