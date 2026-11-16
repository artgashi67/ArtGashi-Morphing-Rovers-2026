"""Separate native-NN tests of morph timing and learning convolution filters.

Start from the protected 27-collection rover. Morph tests change only output
row zero. CNN fits share the same short sequence batches and trainable state /
memory / steering layers; only the selected convolution's trainability differs.
Every exported checkpoint drives all 30 complete scenarios without overrides.
"""
import argparse
import copy
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_state_memory_steering as base
import expand_state_memory_training as expansion
from compare_all_mask_blends import fingerprint, read_scores, run_checkpointed
from test_merged_sigmoid_scales import verify_routes
from morphing_udp import Rover, Record, udp

SOURCE = base.ROOT / "baselines/best_state_memory_2_331062.npy"
OWN = base.PREDICTIVE_RESULTS / "state_memory_expansion_20261116_160255_291520Z"
METHODS = ("fixed_cnn", "learn_conv1", "learn_conv2")
save_json, digest = base.save_json, expansion.digest


def validate(candidate, source, allowed, morph=False):
    restored, original = Rover(candidate.copy()), Rover(source.copy())
    old = dict(original.Control.named_parameters())
    changes = {}
    for name, value in restored.Control.named_parameters():
        before = old[name]
        if name.startswith("output."):
            fixed_row = 1 if morph else 0
            assert torch.equal(value[fixed_row], before[fixed_row]), name
        elif name.split(".")[0] not in allowed:
            assert torch.equal(value, before), name
        if not torch.equal(value, before):
            changes[name] = int(torch.count_nonzero(value != before))
    lower, upper = map(np.asarray, udp.get_bounds())
    assert np.isfinite(candidate).all() and np.all(candidate >= lower) and np.all(candidate <= upper)
    assert np.array_equal(candidate[:484], source[:484])
    assert np.array_equal(candidate[-7:], source[-7:])
    assert np.array_equal(candidate, np.asarray(restored.chromosome))
    return changes


def native(rover, m, s, record, unused):
    with torch.no_grad():
        return udp.run_single_scenario(rover, m, s, record)


def evaluate(name, candidate, folder, output):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "candidate.npy"
    if path.exists():
        assert np.array_equal(np.load(path, allow_pickle=False), candidate)
    else:
        np.save(path, candidate)
    print("Actual saved-NN journeys:", name, flush=True)
    rows = run_checkpointed(candidate, folder, [(m,s) for m in range(6) for s in range(5)],
                            scenario_runner=native, result_prefix="network")
    check = verify_routes(rows, folder / "network_routes.json")
    result = {"method":name, "fitness":float(np.mean([r["fitness"] for r in rows])),
              "collected":int(sum(r["collected"] for r in rows)), "candidate_fingerprint":fingerprint(candidate),
              "candidate":str(path.relative_to(base.ROOT)).replace("\\", "/"),
              "scores":str((folder/"network.csv").relative_to(base.ROOT)).replace("\\", "/"),
              "routes":str((folder/"network_routes.json").relative_to(base.ROOT)).replace("\\", "/"),
              "route_verification":check}
    save_json(folder / "result.json", result)
    print(f"{name}: {result['fitness']:.9f} | collected {result['collected']}/30", flush=True)
    return result


def morph_tests(source, data, output):
    controller = Rover(source.copy()).Control
    with torch.no_grad():
        raw = controller.output(torch.from_numpy(data["features"]))[:,0].numpy()
    eligible = data["states"][:,1] == 0
    assert eligible.any() and np.all(raw > 0)
    lower_bound = float(controller.output.bias[0]-controller.output.weight[0].abs().sum())
    assert lower_bound > 0  # Final tanh bounds every latent value in [-1,1].
    definitions = []
    results = []
    for name, quantile in (("never_request",None), ("request_above_median",.5), ("request_top_quarter",.75)):
        rover = Rover(source.copy())
        threshold = None if quantile is None else float(np.quantile(raw[eligible],quantile))
        with torch.no_grad():
            if quantile is None:
                rover.Control.output.weight[0].zero_()
                rover.Control.output.bias[0].fill_(-1.)
            else:
                rover.Control.output.bias[0].sub_(threshold)
        candidate = np.asarray(rover.chromosome)
        changes = validate(candidate, source, set(), morph=True)
        with torch.no_grad():
            new_raw = rover.Control.output(torch.from_numpy(data["features"]))[:,0].numpy()
        if quantile is not None:
            assert np.allclose(new_raw,raw-threshold,rtol=0,atol=3e-6)
        definition = {"method":name,"subtracted_threshold":threshold,"changed_parameters":changes,
                      "request_fraction_on_recorded_eligible_calls":float(np.mean(new_raw[eligible]>0))}
        definitions.append(definition)
        folder = output / "morph" / name
        folder.mkdir(parents=True,exist_ok=True)
        save_json(folder/"definition.json",definition)
        results.append(evaluate(name,candidate,folder,output))
    diagnostic = {"controller_calls":len(raw),"eligible_calls":int(eligible.sum()),
                  "raw_range":[float(raw.min()),float(raw.max())],
                  "eligible_range":[float(raw[eligible].min()),float(raw[eligible].max())],
                  "global_mode_command_lower_bound":lower_bound,"all_requests_positive":True,
                  "definitions":definitions,
                  "note":"Quantiles are fixed using source journeys, not recomputed during evaluation. Native simulator chooses the mask and enforces cooldown. Selective thresholds probe existing mode confidence; they are not an optimal timing policy."}
    save_json(output/"morph_diagnostic.json",diagnostic)
    return results


class Student(base.Student):
    def __init__(self, controller, method):
        super().__init__(controller, True)
        self.method = method
        for name in ("conv","conv2","lin2"):
            setattr(self,name,copy.deepcopy(getattr(controller,name)).requires_grad_(
                name == {"learn_conv1":"conv","learn_conv2":"conv2"}.get(method)))
        for name in ("activation1","activation3","pool1","pool2"):
            setattr(self,name,copy.deepcopy(getattr(controller,name)))

    def encode(self, landscape):
        x = self.pool1(self.activation1(self.conv(landscape)))
        x = self.pool2(self.activation3(self.conv2(x))).flatten(1)
        return self.lin2(x)


def cache_views(source, data, metadata, output):
    """Replay the exact source observations once; use a disk-backed image array."""
    output.mkdir(parents=True,exist_ok=True)
    path, check_path = output/"landscapes.npy", output/"verification.json"
    identity = {"source":fingerprint(source),"examples":len(data["targets"]),
                "data_positions_sha256":__import__("hashlib").sha256(data["positions"].tobytes()).hexdigest()}
    if check_path.exists():
        check = json.loads(check_path.read_text())
        assert check["identity"]==identity and digest(path)==check["sha256"]
        return np.load(path,mmap_mode="r",allow_pickle=False)
    views = np.lib.format.open_memmap(path,mode="w+",dtype=np.float32,shape=(len(data["targets"]),1,89,89))
    rows = read_scores(base.ROOT/metadata["scores"])
    routes = json.loads((base.ROOT/metadata["routes"]).read_text())
    for case,row in enumerate(rows):
        m,s = divmod(case,5)
        indices = np.flatnonzero(data["case_ids"]==case)
        rover,record,calls = Rover(source.copy()),Record(),0
        def observe(module, inputs, result):
            nonlocal calls
            index = indices[calls]
            assert np.array_equal(inputs[1].detach().reshape(9).numpy(),data["states"][index])
            assert np.array_equal(inputs[2].detach().reshape(40).numpy(),data["input_memories"][index])
            assert np.array_equal(result[2].detach().reshape(40).numpy(),data["features"][index])
            views[index,0] = inputs[0].detach().reshape(89,89).numpy()
            calls += 1
        handle = rover.Control.register_forward_hook(observe)
        try:
            with torch.no_grad():
                result = udp.run_single_scenario(rover,m,s,record)
        finally:
            handle.remove()
        assert calls==len(indices)
        assert abs(float((1+result[0])*result[1])-row["fitness"])<1e-6
        assert (float(result[0])==0)==row["collected"]
        for field in ("x","y","direction","mode","mode_efficiency"):
            assert np.array_equal(record[m][s][field],routes[m][s][field])
        assert np.array_equal(np.asarray(rover.chromosome),source)
        print(f"Verified terrain images {output.name}: {case+1}/30",flush=True)
    views.flush()
    save_json(check_path,{"identity":identity,"sha256":digest(path),"source_replay_exact":True})
    return views


def make_schedule(data_sets, updates, span, streams):
    """Same seeded windows for every arm: half old/own, equal case sampling."""
    rng = np.random.default_rng(44)
    assert streams%2==0
    groups = [[np.flatnonzero(data["case_ids"]==case) for case in range(30)] for data in data_sets]
    schedule = []
    for update in range(updates):
        windows = []
        for stream in range(streams):
            dataset = int(stream>=streams//2)
            case = int(rng.integers(30))
            indices = groups[dataset][case]
            assert len(indices)>=span and np.all(np.diff(indices)==1)
            first = int(rng.integers(len(indices)-span+1))
            windows.append((dataset,indices[first:first+span].tolist()))
        schedule.append(windows)
    return schedule


def window_batch(windows, data_sets, views):
    landscapes = torch.from_numpy(np.stack([views[d][ids] for d,ids in windows]))
    states = torch.from_numpy(np.stack([data_sets[d]["states"][ids] for d,ids in windows]))
    memory = torch.from_numpy(np.stack([data_sets[d]["input_memories"][ids[0]] for d,ids in windows]))
    targets = torch.from_numpy(np.stack([data_sets[d]["targets"][ids] for d,ids in windows]))
    return landscapes,states,memory,targets


def window_predictions(model, batch):
    landscapes,states,memory,targets = batch
    streams,span = targets.shape
    terrain = model.encode(landscapes.reshape(-1,1,89,89)).reshape(streams,span,40)
    outputs = []
    for t in range(span):
        raw,memory = model.step(terrain[:,t],states[:,t],memory)
        outputs.append(raw)
    return torch.stack(outputs,dim=1)


def export(source, model):
    rover = Rover(source.copy())
    allowed = set(base.MODULES)
    selected = {"learn_conv1":"conv","learn_conv2":"conv2"}.get(model.method)
    if selected:
        allowed.add(selected)
    with torch.no_grad():
        for name in (*base.MODULES,"conv","conv2","lin2"):
            getattr(rover.Control,name).load_state_dict(getattr(model,name).state_dict())
        rover.Control.output.weight[1].copy_(model.steering_weight)
        rover.Control.output.bias[1].copy_(model.steering_bias)
    candidate = np.asarray(rover.chromosome)
    changes = validate(candidate,source,allowed)
    return candidate,changes


def audit(source, batch, output):
    models = [Student(Rover(source.copy()).Control,name) for name in METHODS]
    outputs,gradients,counts = {},{},{}
    for name,model in zip(METHODS,models):
        candidate,changes = export(source,model)
        assert np.array_equal(candidate,source) and not changes
        raw = window_predictions(model,batch)
        outputs[name] = raw.detach()
        loss = F.mse_loss(raw,batch[-1]);loss.backward()
        gradients[name] = {n:float(p.grad.norm()) for n,p in model.named_parameters() if p.requires_grad}
        assert all(np.isfinite(v) and v>0 for v in gradients[name].values()),gradients[name]
        counts[name] = sum(p.numel() for p in model.trainable())
    assert counts=={"fixed_cnn":5321,"learn_conv1":6297,"learn_conv2":7385}
    assert all(torch.equal(outputs[METHODS[0]],value) for value in outputs.values())
    shared_error = max(float((p.grad-dict(model.named_parameters())[name].grad).abs().max())
                       for name,p in models[0].named_parameters() if p.requires_grad for model in models[1:])
    assert shared_error<1e-6
    landscapes,states,memory,_ = batch
    control = Rover(source.copy()).Control
    with torch.no_grad():
        native_result = control(landscapes[:,0],states[:,0],memory)
        terrain = models[0].encode(landscapes[:,0])
        _,features = models[0].step(terrain,states[:,0],memory)
    native_error = float((native_result[2]-features).abs().max())
    assert native_error<1e-5
    result = {"initial_predictions_identical":True,"unchanged_export_identical":True,
              "shared_gradient_error":shared_error,"native_feature_error":native_error,
              "parameter_counts":counts,"first_gradient_norms":gradients}
    save_json(output/"cnn_setup_verification.json",result)
    print("CNN matching, export and nonzero gradient checks passed:",counts,flush=True)


def cnn_tests(source, data_sets, views, output, settings):
    schedule = make_schedule(data_sets,max(settings["checkpoints"]),settings["span"],settings["streams"])
    save_json(output/"window_schedule.json",schedule)
    first_batch = window_batch(schedule[0],data_sets,views)
    audit(source,first_batch,output)
    results = []
    for name in METHODS:
        model = Student(Rover(source.copy()).Control,name)
        parameters = model.trainable()
        optimizer = torch.optim.Adam(parameters,lr=settings["learning_rate"])
        folder = output/"cnn"/name;folder.mkdir(parents=True,exist_ok=True)
        history = []
        started = perf_counter()
        for update,windows in enumerate(schedule,1):
            batch = window_batch(windows,data_sets,views)
            optimizer.zero_grad()
            raw = window_predictions(model,batch)
            loss = F.mse_loss(raw,batch[-1])
            loss.backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in parameters)
            torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                for p in parameters:
                    p.clamp_(-100,100)
            history.append({"update":update,"window_raw_mse":float(loss.detach())})
            if update%25==0:
                print(f"{name} update {update} | batch MSE {float(loss.detach()):.6f} | {perf_counter()-started:.1f}s",flush=True)
            if update in settings["checkpoints"]:
                candidate,changes = export(source,model)
                selected = {"learn_conv1":"conv.weight","learn_conv2":"conv2.weight"}.get(name)
                if selected:
                    assert changes.get(selected,0)>0
                restored = Student(Rover(candidate.copy()).Control,name)
                with torch.no_grad():
                    a,b = window_predictions(model,first_batch),window_predictions(restored,first_batch)
                assert torch.equal(a,b)
                checkpoint = folder/f"update_{update}";checkpoint.mkdir(exist_ok=True)
                torch.save({"model":model.state_dict(),"optimizer":optimizer.state_dict(),"update":update},checkpoint/"training_state.pt")
                save_json(checkpoint/"fit.json",{"changed_parameters":changes,"exported_predictions_match_exactly":True,
                          "first_batch_raw_mse":float(F.mse_loss(a,first_batch[-1])),
                          "fit_seconds":perf_counter()-started})
                results.append(evaluate(f"{name}_{update}",candidate,checkpoint,output))
        base.original.write_csv(folder/"training_history.csv",history)
    return results


def references():
    results = []
    for name,path in (("starting_27_collection",SOURCE),("previous_strict_fitness",base.ROOT/"baselines/best_state_memory_2_330892.npy")):
        meta = json.loads(path.with_suffix(".json").read_text())
        candidate = np.load(path,allow_pickle=False)
        assert digest(path)==meta["file_sha256"] and fingerprint(candidate)==meta["candidate_fingerprint"]
        rows = read_scores(base.ROOT/meta["scores"])
        verify_routes(rows,base.ROOT/meta["routes"])
        results.append({"method":name,"fitness":float(np.mean([r["fitness"] for r in rows])),
                        "collected":int(sum(r["collected"] for r in rows)),"candidate_fingerprint":fingerprint(candidate),
                        "candidate":str(path.relative_to(base.ROOT)).replace("\\","/"),"scores":meta["scores"],"routes":meta["routes"]})
    return results


def finish(output,settings,started):
    results = references()
    paths = [path for phase in ("morph","cnn") for path in (output/phase).rglob("result.json")]
    for path in sorted(paths):
        results.append(json.loads(path.read_text()))
    winner = min(results,key=lambda r:r["fitness"])
    collection = max(results,key=lambda r:(r["collected"],-r["fitness"]))
    confirmations,protected = {},{}
    for role,selected in (("fitness",winner),("collection",collection)):
        name = selected["method"]
        if name in ("starting_27_collection","previous_strict_fitness"):
            continue
        candidate = np.load(base.ROOT/selected["candidate"],allow_pickle=False)
        if name not in confirmations:
            repeated = evaluate(name,candidate,output/"confirmations"/name,output)
            assert read_scores(base.ROOT/repeated["scores"])==read_scores(base.ROOT/selected["scores"])
            assert json.loads((base.ROOT/repeated["routes"]).read_text())==json.loads((base.ROOT/selected["routes"]).read_text())
            confirmations[name] = repeated
        saved = base.ROOT/"baselines"/(f"best_cnn_morph_{selected['fitness']:.6f}".replace(".","_")+".npy")
        payload = (base.ROOT/selected["candidate"]).read_bytes()
        if saved.exists():
            assert saved.read_bytes()==payload
        else:
            saved.write_bytes(payload)
        save_json(saved.with_suffix(".json"),{"role":f"Verified {role} selection from CNN/morph comparison",
                  "source":selected["candidate"],"scores":selected["scores"],"routes":selected["routes"],
                  "file_sha256":digest(saved),"candidate_fingerprint":selected["candidate_fingerprint"],
                  "mean_scenario_fitness":selected["fitness"],"collected":selected["collected"],
                  "confirmation":confirmations[name]["routes"],"confirmation_passed":True,"known_scenarios_only":True})
        protected[role] = str(saved.relative_to(base.ROOT)).replace("\\","/")
    summary = {"complete":True,**settings,"results":results,"fitness_winner":winner["method"],
               "collection_winner":collection["method"],"protected_candidates":protected,
               "new_evaluation_journeys":30*(len(results)-2),"new_confirmation_journeys":30*len(confirmations),
               "minutes":(perf_counter()-started)/60,
               "note":"Morph and CNN changes tested separately. CNN fits use 16-step windows initialized from recorded source memory; each model generates memory within the window. Matched minibatches, old/own mixture and optimizer budget. Native full journeys decide selection; known optimization scenarios only."}
    save_json(output/"summary.json",summary)
    base.original.write_csv(output/"comparison.csv",[{k:r[k] for k in ("method","fitness","collected","candidate_fingerprint")} for r in results])
    print(json.dumps({k:summary[k] for k in ("results","fitness_winner","collection_winner","minutes")},indent=2),flush=True)
    if sys.platform=="win32":
        import winsound
        winsound.MessageBeep()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--resume",type=Path)
    parser.add_argument("--phase",choices=("morph","cnn","all"),default="all")
    parser.add_argument("--checkpoints",type=int,nargs="+",default=[25,100])
    args = parser.parse_args()
    if args.output and args.resume:
        parser.error("Use --output or --resume")
    assert args.checkpoints==sorted(set(args.checkpoints)) and min(args.checkpoints)>0
    started = perf_counter();torch.set_num_threads(1);torch.manual_seed(44)
    source = np.load(SOURCE,allow_pickle=False)
    metadata = json.loads(SOURCE.with_suffix(".json").read_text())
    own_settings = json.loads((OWN/"settings.json").read_text())
    assert digest(SOURCE)==metadata["file_sha256"]==own_settings["source_file_sha256"]
    assert fingerprint(source)==metadata["candidate_fingerprint"]
    assert base.original.identity(source)==own_settings["source_identity"]
    datasets = [expansion.load_data(base.DATA/"training_examples.npz"),expansion.load_data(OWN/"own_journey_examples.npz")]
    assert digest(base.DATA/"training_examples.npz")==own_settings["old_dataset_sha256"]
    for case,check in enumerate(json.loads((OWN/"collection.json").read_text())):
        m,s = divmod(case,5)
        path = OWN/"collection"/f"map_{m+1}_scenario_{s+1}"/"examples.npz"
        assert check["identity"]["source"]==fingerprint(source) and check["sha256"]==digest(path)
        piece = expansion.load_data(path)
        assert all(np.array_equal(values,datasets[1][key][datasets[1]["case_ids"]==case]) for key,values in piece.items())
    settings = {"source_identity":base.original.identity(source),"source_sha256":digest(SOURCE),
                "runner_sha256":digest(Path(__file__)),"core_sha256":digest(Path(base.__file__)),
                "old_data_sha256":digest(base.DATA/"training_examples.npz"),"own_data_sha256":digest(OWN/"own_journey_examples.npz"),
                "phase":args.phase,"checkpoints":args.checkpoints,"learning_rate":.0001,"gradient_clip":1.,
                "span":16,"streams":8,"sampling_seed":44,"cnn_methods":list(METHODS),
                "label_rule":own_settings["label_rule"],"old_examples":len(datasets[0]["targets"]),"own_examples":len(datasets[1]["targets"])}
    output = args.resume or args.output or base.PREDICTIVE_RESULTS/("cnn_morph_"+datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%fZ"))
    if args.resume:
        assert json.loads((output/"settings.json").read_text())==settings
    else:
        output.mkdir(parents=True,exist_ok=False)
        save_json(output/"settings.json",settings)
        np.save(output/"starting_candidate.npy",source)
        (output/"runner_snapshot.py").write_bytes(Path(__file__).read_bytes())
    print("Results:",output,flush=True)
    if args.phase in ("morph","all"):
        morph_tests(source,datasets[1],output)
    if args.phase in ("cnn","all"):
        old_source = np.load(base.WORKING_BASELINE,allow_pickle=False)
        old_meta = json.loads(base.WORKING_BASELINE.with_suffix(".json").read_text())
        assert digest(base.WORKING_BASELINE)==old_meta["file_sha256"]
        for name in ("conv","conv2"):
            assert all(torch.equal(a,b) for a,b in zip(getattr(Rover(source.copy()).Control,name).parameters(),getattr(Rover(old_source.copy()).Control,name).parameters()))
        assert np.array_equal(old_source[-7:],source[-7:])
        views = [cache_views(collector,data,meta,output/"inputs"/name) for collector,data,meta,name in
                 ((old_source,datasets[0],old_meta,"old"),(source,datasets[1],metadata,"own"))]
        cnn_tests(source,datasets,views,output,settings)
    finish(output,settings,started)


if __name__=="__main__":
    main()
