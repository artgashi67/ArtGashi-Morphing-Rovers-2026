"""Matched state/memory training with fixed versus trainable terrain projection.

Reuse the exact old/own-journey mixture from expansion round 3. Cache inputs
to lin2 (256 CNN features), rather than its outputs. Only lin2 trainability
differs between arms; saved NNs drive all 30 actual scenarios at each checkpoint.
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_state_memory_steering as base
import expand_state_memory_training as expansion
from compare_all_mask_blends import fingerprint, read_scores, run_checkpointed
from test_merged_sigmoid_scales import verify_routes
from morphing_udp import Rover, Record, udp

SOURCE = base.ROOT / "baselines/best_state_memory_2_331062.npy"
OWN = base.PREDICTIVE_RESULTS / "state_memory_expansion_20261116_160255_291520Z"
METHODS = ("fixed_lin2", "learn_lin2")
save_json = base.save_json
digest = expansion.digest


class Student(base.Student):
    def __init__(self, controller, learn_lin2):
        super().__init__(controller, True)
        self.lin2 = copy.deepcopy(controller.lin2).requires_grad_(learn_lin2)
        self.learn_lin2 = learn_lin2

    def step(self, terrain, state, memory):
        return super().step(self.lin2(terrain), state, memory)


def cache_features(source, data, rows, routes, output):
    """Replay a dataset's original collector, checking all saved observations."""
    pieces, checks = [], []
    for case, row in enumerate(rows):
        m, s = divmod(case, 5)
        indices = np.flatnonzero(data["case_ids"] == case)
        folder = output / f"map_{m+1}_scenario_{s+1}"
        folder.mkdir(parents=True, exist_ok=True)
        path, check_path = folder / "cnn_features.npy", folder / "verification.json"
        identity = {"source_fingerprint": fingerprint(source), "map":m+1, "scenario":s+1, "examples":len(indices)}
        if check_path.exists():
            check = json.loads(check_path.read_text())
            assert check["identity"] == identity and check["sha256"] == digest(path)
            values = np.load(path, allow_pickle=False)
        else:
            rover, record = Rover(source.copy()), Record()
            values, calls = [], 0
            def capture(module, inputs):
                values.append(inputs[0].detach().reshape(256).numpy().copy())
            def observe(module, inputs, result):
                nonlocal calls
                index = indices[calls]
                assert np.array_equal(inputs[1].detach().reshape(9).numpy(), data["states"][index])
                assert np.array_equal(inputs[2].detach().reshape(40).numpy(), data["input_memories"][index])
                assert np.array_equal(result[2].detach().reshape(40).numpy(), data["features"][index])
                calls += 1
            handles = [rover.Control.lin2.register_forward_pre_hook(capture), rover.Control.register_forward_hook(observe)]
            try:
                with torch.no_grad():
                    result = udp.run_single_scenario(rover, m, s, record)
            finally:
                for handle in handles:
                    handle.remove()
            assert calls == len(indices) == len(values)
            assert abs(float((1+result[0])*result[1])-row["fitness"]) < 1e-6
            assert (float(result[0])==0) == row["collected"]
            for field in ("x", "y", "direction", "mode", "mode_efficiency"):
                assert np.array_equal(record[m][s][field], routes[m][s][field]), field
            assert np.array_equal(np.asarray(rover.chromosome), source)
            values = np.asarray(values, dtype=np.float32)
            np.save(path, values)
            check = {"identity":identity, "sha256":digest(path),
                     "source_states_memories_features_and_routes_match_exactly":True}
            save_json(check_path, check)
        assert values.shape == (len(indices),256) and np.isfinite(values).all()
        pieces.append(values);checks.append(check)
        print(f"CNN cache {output.name}: {case+1}/30", flush=True)
    flat = np.concatenate(pieces)
    np.save(output / "cnn_features.npy", flat)
    save_json(output / "verification.json", checks)
    return flat


def padded(flat, data):
    # Reuse tested state/target weighting and padding, replacing only terrain width.
    batch = base.padded(np.zeros((len(flat),40),dtype=np.float32), data)
    batch["terrain"] = torch.zeros(30,batch["targets"].shape[1],256)
    for case in range(30):
        values = flat[data["case_ids"]==case]
        batch["terrain"][case,:len(values)] = torch.from_numpy(values)
    return batch


def export(source, model):
    rover = Rover(source.copy())
    with torch.no_grad():
        for name in (*base.MODULES,"lin2"):
            getattr(rover.Control,name).load_state_dict(getattr(model,name).state_dict())
        rover.Control.output.weight[1].copy_(model.steering_weight)
        rover.Control.output.bias[1].copy_(model.steering_bias)
    old = dict(Rover(source.copy()).Control.named_parameters())
    allowed = set(base.MODULES) | ({"lin2"} if model.learn_lin2 else set())
    changed = {}
    for name,value in rover.Control.named_parameters():
        if name in ("output.weight","output.bias"):
            assert torch.equal(value[0],old[name][0])
        elif name.split(".")[0] not in allowed:
            assert torch.equal(value,old[name]), name
        if not torch.equal(value,old[name]):
            changed[name] = int(torch.count_nonzero(value!=old[name]))
    candidate = np.asarray(rover.chromosome).copy()
    lower,upper = map(np.asarray,udp.get_bounds())
    assert np.isfinite(candidate).all() and np.all(candidate>=lower) and np.all(candidate<=upper)
    assert np.array_equal(candidate[:484],source[:484]) and np.array_equal(candidate[-7:],source[-7:])
    assert np.array_equal(candidate,np.asarray(Rover(candidate.copy()).chromosome))
    return candidate,changed


def audit(source, batch, data_sets, output):
    control,expanded = [Student(Rover(source.copy()).Control,flag) for flag in (False,True)]
    count = lambda model:sum(p.numel() for p in model.trainable())
    assert (count(control),count(expanded))==(5321,15561)
    with torch.no_grad():
        raw_a,features_a = base.run_streams(control,batch)
        raw_b,features_b = base.run_streams(expanded,batch)
    assert torch.equal(raw_a,raw_b) and torch.equal(features_a,features_b)
    candidate,changes = export(source,expanded)
    assert np.array_equal(candidate,source) and not changes
    # One-step predictions with recorded source memory check CNN decomposition.
    errors = []
    for flat,data,collector in data_sets:
        model = Student(Rover(collector.copy()).Control,False)
        with torch.no_grad():
            _,features = model.step(torch.from_numpy(flat),torch.from_numpy(data["states"]),torch.from_numpy(data["input_memories"]))
        errors.append(float((features-torch.from_numpy(data["features"])).abs().max()))
    assert max(errors)<1e-4
    for model in (control,expanded):
        model.zero_grad()
        base.run_streams(model,batch,16,backward=True)
    norms = {name:float(p.grad.norm()) for name,p in expanded.named_parameters() if p.requires_grad}
    assert all(np.isfinite(v) and v>0 for v in norms.values())
    shared_error = max(float((p.grad-dict(expanded.named_parameters())[name].grad).abs().max())
                       for name,p in control.named_parameters() if p.requires_grad)
    assert shared_error<1e-6
    result = {"initial_predictions_identical":True,"unchanged_export_identical":True,
              "parameter_counts":{"fixed_lin2":5321,"learn_lin2":15561},
              "maximum_native_feature_errors":errors,"maximum_shared_initial_gradient_error":shared_error,
              "expanded_first_gradient_norms":norms}
    save_json(output / "initial_verification.json",result)
    print("Matched setup and lin2 gradient checks passed.",flush=True)
    return result


def train(source, batch, name, output, settings):
    model = Student(Rover(source.copy()).Control,name=="learn_lin2")
    parameters = model.trainable()
    optimizer = torch.optim.Adam(parameters,lr=settings["learning_rate"])
    history,snapshots = [],[]
    started = perf_counter()
    for update in range(max(settings["checkpoints"])+1):
        if update%25==0 or update in settings["checkpoints"]:
            with torch.no_grad():
                raw,features = base.run_streams(model,batch,settings["truncation"])
                measures = base.metrics(model,batch,raw,features)
            assert all(np.isfinite(v) for v in measures.values())
            history.append({"update":update,**measures})
            print(f"{name} {update} updates | raw MSE {measures['raw_mse']:.6f} | {perf_counter()-started:.1f} s",flush=True)
        if update in settings["checkpoints"]:
            candidate,changes = export(source,model)
            folder = output / f"update_{update}";folder.mkdir(exist_ok=True)
            path = folder / "candidate.npy"
            if path.exists():
                assert np.array_equal(np.load(path,allow_pickle=False),candidate),"Training replay differs"
            else:
                np.save(path,candidate)
            restored = Student(Rover(np.load(path,allow_pickle=False)).Control,model.learn_lin2)
            with torch.no_grad():
                restored_raw,_ = base.run_streams(restored,batch,settings["truncation"])
            assert torch.equal(raw,restored_raw)
            if model.learn_lin2:
                assert changes.get("lin2.weight",0)>0
            info = {"arm":name,"update":update,"fit":measures,"changed_parameters":changes,
                    "candidate_fingerprint":fingerprint(candidate),"exported_predictions_match_exactly":True,
                    "training_seconds":perf_counter()-started}
            save_json(folder / "fit.json",info)
            # Retain optimizer state for any deliberate future continuation.
            torch.save({"model":model.state_dict(),"optimizer":optimizer.state_dict(),"update":update},folder / "training_state.pt")
            snapshots.append((folder,candidate,info))
        if update==max(settings["checkpoints"]):
            break
        optimizer.zero_grad()
        base.run_streams(model,batch,settings["truncation"],backward=True)
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in parameters)
        torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():
            for p in parameters:
                p.clamp_(-100,100)
    base.original.write_csv(output / "training_history.csv",history)
    return snapshots


def finish(source, metadata, snapshots, output, settings, audit_result, started):
    cases = [(m,s) for m in range(6) for s in range(5)]
    strict_path = base.ROOT / "baselines/best_state_memory_2_330892.npy"
    strict_meta = json.loads(strict_path.with_suffix(".json").read_text())
    assert digest(strict_path)==strict_meta["file_sha256"]
    entries = []
    for name,candidate,meta,path in (("starting_27_collection",source,metadata,SOURCE),
                                     ("previous_strict_fitness",np.load(strict_path,allow_pickle=False),strict_meta,strict_path)):
        rows = read_scores(base.ROOT / meta["scores"])
        routes = base.ROOT / meta["routes"]
        verify_routes(rows,routes)
        entries.append((name,candidate,rows,routes,path))
    checks = {}
    def native(rover,m,s,record,unused):
        with torch.no_grad():
            return udp.run_single_scenario(rover,m,s,record)
    for folder,candidate,info in snapshots:
        name = f"{info['arm']}_{info['update']}"
        print("Actual saved-NN journeys:",name,flush=True)
        rows = run_checkpointed(candidate,folder,cases,scenario_runner=native,result_prefix="network")
        routes = folder / "network_routes.json"
        checks[name] = verify_routes(rows,routes)
        entries.append((name,candidate,rows,routes,folder / "candidate.npy"))
    results = [{"method":name,"fitness":float(np.mean([r["fitness"] for r in rows])),
                "collected":int(sum(r["collected"] for r in rows)),"candidate_fingerprint":fingerprint(candidate),
                "candidate":str(path.relative_to(base.ROOT)).replace("\\","/"),
                "scores":str(routes.with_name("network.csv").relative_to(base.ROOT)).replace("\\","/"),
                "routes":str(routes.relative_to(base.ROOT)).replace("\\","/")}
               for name,candidate,rows,routes,path in entries]
    winner = min(results,key=lambda r:r["fitness"])
    collection = max(results,key=lambda r:(r["collected"],-r["fitness"]))
    confirmations, protected = {}, {}
    for role,selected in (("fitness",winner),("collection",collection)):
        name = selected["method"]
        if name in ("starting_27_collection","previous_strict_fitness"):
            continue
        _,candidate,expected,route,path = next(e for e in entries if e[0]==name)
        if name not in confirmations:
            folder = output / "confirmations" / name;folder.mkdir(parents=True,exist_ok=True)
            print("Independent saved-winner repeat:",name,flush=True)
            rows = run_checkpointed(np.load(path,allow_pickle=False),folder,cases,scenario_runner=native,result_prefix="network")
            assert rows==expected
            assert json.loads(route.read_text())==json.loads((folder / "network_routes.json").read_text())
            confirmations[name] = verify_routes(rows,folder / "network_routes.json")
        saved = base.ROOT / "baselines" / (f"best_lin2_experiment_{selected['fitness']:.6f}".replace(".","_")+".npy")
        if saved.exists():
            assert saved.read_bytes()==path.read_bytes()
        else:
            saved.write_bytes(path.read_bytes())
        save_json(saved.with_suffix(".json"),{"role":f"Verified {role} winner in matched lin2 experiment",
                  "source":selected["candidate"],"scores":selected["scores"],"routes":selected["routes"],
                  "candidate_fingerprint":selected["candidate_fingerprint"],"file_sha256":digest(saved),
                  "mean_scenario_fitness":selected["fitness"],"collected":selected["collected"],
                  "confirmation":str((output/"confirmations"/name/"network_routes.json").relative_to(base.ROOT)).replace("\\","/"),
                  "confirmation_passed":True,"method":name,"source_identity":settings["source_identity"],
                  "known_scenarios_only":True})
        protected[role] = str(saved.relative_to(base.ROOT)).replace("\\","/")
    for filename,selected in (("best_candidate.npy",winner),("best_collection_candidate.npy",collection)):
        np.save(output/filename,next(e[1] for e in entries if e[0]==selected["method"]))
    control_best = min((r for r in results if r["method"].startswith("fixed_lin2_")),key=lambda r:r["fitness"])
    expanded_best = min((r for r in results if r["method"].startswith("learn_lin2_")),key=lambda r:r["fitness"])
    summary = {"complete":True,**settings,"results":results,"fitness_winner":winner["method"],
               "collection_winner":collection["method"],"best_matched_control":control_best,
               "best_expanded_model":expanded_best,"initial_verification":audit_result,
               "route_checks":checks,"confirmations":confirmations,"protected_candidates":protected,
               "new_evaluation_journeys":len(snapshots)*30,"new_confirmation_journeys":len(confirmations)*30,
               "minutes":(perf_counter()-started)/60,
               "note":"Only lin2 trainability differs. Same recorded observations, labels, sequence memory handling, loss weights and optimizer budget. Fixed CNN/masks. Actual exported NNs drive native evaluations without teacher overrides. Known scenarios only."}
    save_json(output/"summary.json",summary)
    base.original.write_csv(output/"comparison.csv",results)
    base.original.write_csv(output/"scenario_comparison.csv",[{"method":name,**r} for name,candidate,rows,routes,path in entries for r in rows])
    plot(output,summary)
    print(json.dumps({k:summary[k] for k in ("results","fitness_winner","collection_winner","minutes")},indent=2),flush=True)
    if sys.platform=="win32":
        import winsound
        winsound.MessageBeep()


def plot(output, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(1,2,figsize=(13,5),layout="constrained")
    for name,label in (("fixed_lin2","Control: 5,321 trainable"),("learn_lin2","Learn lin2: 15,561 trainable")):
        rows = [r for r in summary["results"] if r["method"].startswith(name+"_")]
        updates = [int(r["method"].rsplit("_",1)[1]) for r in rows]
        axes[0].plot(updates,[r["fitness"] for r in rows],"o-",label=label)
        axes[1].plot(updates,[r["collected"] for r in rows],"o-",label=label)
    axes[0].axhline(summary["results"][0]["fitness"],color="black",linestyle="--",label="Starting 27-collection NN")
    axes[1].axhline(27,color="black",linestyle="--")
    axes[0].set(title="Actual saved-NN fitness",xlabel="Additional Adam updates",ylabel="Mean fitness (lower is better)")
    axes[1].set(title="Actual sample collections",xlabel="Additional Adam updates",ylabel="Collected / 30",ylim=(0,31))
    axes[0].legend(fontsize=8);axes[1].legend(fontsize=8)
    fig.savefig(output/"terrain_projection_comparison.png",dpi=140);plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--resume",type=Path)
    parser.add_argument("--check-only",action="store_true")
    args = parser.parse_args()
    if args.output and args.resume:
        parser.error("Use --output or --resume")
    started = perf_counter();torch.set_num_threads(1);torch.manual_seed(44)
    source = np.load(SOURCE,allow_pickle=False)
    metadata = json.loads(SOURCE.with_suffix(".json").read_text())
    own_settings = json.loads((OWN/"settings.json").read_text())
    identity = base.original.identity(source)
    assert identity==own_settings["source_identity"]
    assert fingerprint(source)==metadata["candidate_fingerprint"]
    assert digest(SOURCE)==metadata["file_sha256"]==own_settings["source_file_sha256"]
    assert digest(SOURCE.with_suffix(".json"))==own_settings["source_metadata_sha256"]
    assert digest(base.DATA/"training_examples.npz")==own_settings["old_dataset_sha256"]
    old_data = expansion.load_data(base.DATA/"training_examples.npz")
    new_data = expansion.load_data(OWN/"own_journey_examples.npz")
    # The global new dataset must match every previously verified case archive.
    for case,check in enumerate(json.loads((OWN/"collection.json").read_text())):
        m,s = divmod(case,5)
        path = OWN/"collection"/f"map_{m+1}_scenario_{s+1}"/"examples.npz"
        assert check["identity"]["source"]==fingerprint(source) and check["sha256"]==digest(path)
        piece = expansion.load_data(path)
        for key,values in piece.items():
            assert np.array_equal(values,new_data[key][new_data["case_ids"]==case])
    old_source = np.load(base.WORKING_BASELINE,allow_pickle=False)
    old_meta = json.loads(base.WORKING_BASELINE.with_suffix(".json").read_text())
    assert digest(base.WORKING_BASELINE)==old_meta["file_sha256"]
    old_controller,new_controller = Rover(old_source.copy()).Control,Rover(source.copy()).Control
    for name in ("conv","conv2"):
        for a,b in zip(getattr(old_controller,name).parameters(),getattr(new_controller,name).parameters()):
            assert torch.equal(a,b)
    assert np.array_equal(old_source[-7:],source[-7:])
    settings = {"source_identity":identity,"source_file_sha256":digest(SOURCE),
                "source_metadata_sha256":digest(SOURCE.with_suffix(".json")),
                "datasets":{"old":digest(base.DATA/"training_examples.npz"),"own":digest(OWN/"own_journey_examples.npz")},
                "old_collector_fingerprint":fingerprint(old_source),"own_collector_fingerprint":fingerprint(source),
                "core_sha256":digest(Path(base.__file__)),"expansion_sha256":digest(Path(expansion.__file__)),
                "runner_sha256":digest(Path(__file__)),"methods":list(METHODS),
                "parameter_counts":{"fixed_lin2":5321,"learn_lin2":15561},
                "checkpoints":[25,100,300],"learning_rate":.0001,"gradient_clip":1.,"truncation":16,
                "mixture":"50 percent original examples, 50 percent verified 27-collection source journeys; equal total weight per scenario within each set",
                "teacher_rule":own_settings["label_rule"],"old_examples":len(old_data["targets"]),"own_examples":len(new_data["targets"]),
                "fixed_scope":["conv","conv2","morph output row","masks","pooling and activations"]}
    output = args.resume or args.output or base.PREDICTIVE_RESULTS/("terrain_projection_"+datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%fZ"))
    if args.resume:
        assert json.loads((output/"settings.json").read_text())==settings
    else:
        output.mkdir(parents=True,exist_ok=False)
        save_json(output/"settings.json",settings);np.save(output/"starting_candidate.npy",source)
        (output/"runner_snapshot.py").write_bytes(Path(__file__).read_bytes())
    print("Results:",output,flush=True)
    old_rows,new_rows = [read_scores(base.ROOT/meta["scores"]) for meta in (old_meta,metadata)]
    expected_cases = [(m+1,s+1) for m in range(6) for s in range(5)]
    assert all([(r["map"],r["scenario"]) for r in rows]==expected_cases for rows in (old_rows,new_rows))
    old_flat = cache_features(old_source,old_data,old_rows,json.loads((base.ROOT/old_meta["routes"]).read_text()),output/"inputs/old")
    new_flat = cache_features(source,new_data,new_rows,json.loads((base.ROOT/metadata["routes"]).read_text()),output/"inputs/own")
    batch = expansion.combine(padded(old_flat,old_data),padded(new_flat,new_data))
    initial = audit(source,batch,((old_flat,old_data,old_source),(new_flat,new_data,source)),output)
    if args.check_only:
        print("Cache, matching and gradient checks passed. No training or evaluation. Use --resume",output,flush=True)
        return
    snapshots = []
    for name in METHODS:
        folder = output/name;folder.mkdir(exist_ok=True)
        snapshots.extend(train(source,batch,name,folder,settings))
    finish(source,metadata,snapshots,output,settings,initial,started)


if __name__=="__main__":
    main()
