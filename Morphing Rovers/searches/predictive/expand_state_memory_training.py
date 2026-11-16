"""Expand the verified state/memory fit: duration versus own-journey labels.

Both arms start from the same saved winner. Old-only continuation and a 50/50
old/new mixture get identical Adam updates and checkpoints. Teachers label the
collector's unchanged journeys; only exported native NNs drive evaluations.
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_state_memory_steering as base
from compare_approach_weighting import collect_case as label_case
from compare_all_mask_blends import fingerprint, read_scores, run_checkpointed
from test_merged_sigmoid_scales import verify_routes
from morphing_udp import Rover, udp

DEFAULT_SOURCE = base.ROOT / "baselines/best_state_memory_3_038392.npy"
FIRST_RUN = base.PREDICTIVE_RESULTS / "state_memory_steering_20261116_152242_505226Z"
save_json = base.save_json


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_data(path):
    with np.load(path, allow_pickle=False) as saved:
        return {key: saved[key].copy() for key in saved.files}


def collect(source, metadata, output, settings):
    """Reuse the established hybrid-label collector, then cache fixed terrain."""
    rows = read_scores(base.ROOT / metadata["scores"])
    route_file = base.ROOT / metadata["routes"]
    verify_routes(rows, route_file)
    routes = json.loads(route_file.read_text())
    pieces, cases, provenance = [], [], []
    for case, row in enumerate(rows):
        m, s = divmod(case, 5)
        folder = output / "collection" / f"map_{m+1}_scenario_{s+1}"
        folder.mkdir(parents=True, exist_ok=True)
        path, check_path = folder / "examples.npz", folder / "verification.json"
        identity = {"source": fingerprint(source), "map":m+1, "scenario":s+1,
                    "label_rule":settings["label_rule"], "collector_sha256":settings["collector_sha256"]}
        started = perf_counter()
        if check_path.exists():
            check = json.loads(check_path.read_text())
            assert check["identity"] == identity and check["sha256"] == digest(path)
            data = load_data(path)
        else:
            print(f"Observing teacher labels on winner journey {case+1}/30...", flush=True)
            data = label_case(source,m,s,routes[m][s],row,44.)
            assert len(data["targets"]) == len(routes[m][s]["x"])-1
            np.savez_compressed(path,**data)
            check = {"identity":identity,"sha256":digest(path),"examples":len(data["targets"]),
                     "unchanged_native_route_verified":True,"seconds":perf_counter()-started}
            save_json(check_path,check)
        pieces.append(data)
        cases.append(np.full(len(data["targets"]),case,dtype=np.int64))
        provenance.append(check)
        print(f"Labels {case+1}/30 | {len(data['targets'])} examples | {perf_counter()-started:.1f} s",flush=True)
    data = {key:np.concatenate([piece[key] for piece in pieces]) for key in pieces[0]}
    data["case_ids"] = np.concatenate(cases)
    np.savez_compressed(output / "own_journey_examples.npz",**data)
    save_json(output / "collection.json",provenance)
    # Native no-teacher replay verifies every state, memory, feature and route
    # while capturing lin2. This also checks that advice did not steer collection.
    terrain_folder = output / "new_terrain";terrain_folder.mkdir(exist_ok=True)
    terrain = base.prepare(source,data,rows,routes,terrain_folder)
    return base.padded(terrain,data),data


def combine(old, new):
    """Two sets of 30 independent sequences, each set with half the total loss."""
    result = {}
    length = max(old["targets"].shape[1],new["targets"].shape[1])
    for name in old:
        padded = []
        for batch in (old,new):
            value = batch[name]
            shape = (value.shape[0],length,*value.shape[2:])
            piece = torch.zeros(shape,dtype=value.dtype)
            piece[:,:value.shape[1]] = value
            padded.append(piece)
        result[name] = torch.cat(padded,dim=0)
    result["weights"] *= .5
    assert abs(float(result["weights"].sum())-1)<1e-6
    assert torch.allclose(result["weights"].sum(1),torch.full((60,),1/60))
    return result


def fit(source, batch, name, folder, settings):
    model = base.Student(Rover(source.copy()).Control,True)
    parameters = model.trainable()
    assert sum(p.numel() for p in parameters)==5321
    # Each continuation deliberately starts fresh Adam state; both arms match.
    optimizer = torch.optim.Adam(parameters,lr=settings["learning_rate"])
    history, snapshots, gradients = [],[],None
    started = perf_counter()
    for update in range(max(settings["checkpoints"])+1):
        if update%25==0 or update in settings["checkpoints"]:
            with torch.no_grad():
                raw,features = base.run_streams(model,batch,settings["truncation"])
                measures = base.metrics(model,batch,raw,features)
            assert all(np.isfinite(value) for value in measures.values())
            history.append({"update":update,**measures})
            print(f"{name} {update} updates | raw MSE {measures['raw_mse']:.6f} | {perf_counter()-started:.1f} s",flush=True)
        if update in settings["checkpoints"]:
            candidate,changed = base.export(source,model)
            snapshot = folder / f"update_{update}";snapshot.mkdir(exist_ok=True)
            path = snapshot / "candidate.npy"
            if path.exists():
                assert np.array_equal(candidate,np.load(path,allow_pickle=False))
            else:
                np.save(path,candidate)
            restored = base.Student(Rover(np.load(path,allow_pickle=False)).Control,True)
            with torch.no_grad():
                restored_raw,_ = base.run_streams(restored,batch,settings["truncation"])
            assert torch.equal(raw,restored_raw)
            info = {"arm":name,"update":update,"fit":measures,"changes":changed,
                    "candidate_fingerprint":fingerprint(candidate),"first_backward_gradients":gradients,
                    "saved_predictions_match_exactly":True,"training_seconds":perf_counter()-started}
            save_json(snapshot / "fit.json",info)
            snapshots.append((snapshot,candidate,info))
        if update==max(settings["checkpoints"]):
            break
        optimizer.zero_grad()
        base.run_streams(model,batch,settings["truncation"],backward=True)
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in parameters)
        if gradients is None:
            gradients = {n:float(p.grad.norm()) for n,p in model.named_parameters() if p.requires_grad}
            assert all(np.isfinite(v) and v>0 for v in gradients.values())
        torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():
            for p in parameters:
                p.clamp_(-100,100)
    base.original.write_csv(folder / "training_history.csv",history)
    return snapshots


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=DEFAULT_SOURCE)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--resume",type=Path)
    parser.add_argument("--checkpoints",type=int,nargs="+",default=[25,100,300])
    parser.add_argument("--collect-only",action="store_true")
    args = parser.parse_args()
    if args.output and args.resume:
        parser.error("Use --output or --resume")
    if args.checkpoints!=sorted(set(args.checkpoints)) or min(args.checkpoints)<1:
        parser.error("Checkpoints must be increasing positive integers")
    start = perf_counter();torch.set_num_threads(1);torch.manual_seed(44)
    source_path = args.source.resolve()
    source = np.load(source_path,allow_pickle=False)
    metadata = json.loads(source_path.with_suffix(".json").read_text())
    assert metadata["candidate_fingerprint"]==fingerprint(source)
    assert metadata["file_sha256"]==digest(source_path)
    original_data = load_data(base.DATA / "training_examples.npz")
    original_terrain = np.load(FIRST_RUN / "terrain_inputs.npy",allow_pickle=False)
    previous = json.loads((FIRST_RUN / "summary.json").read_text())
    assert digest(base.DATA / "training_examples.npz")==previous["dataset_sha256"]
    # Old terrain cache is valid for the new source only while the entire terrain
    # branch and activation/pooling codes are exactly unchanged.
    old_controller = Rover(np.load(FIRST_RUN / "starting_candidate.npy",allow_pickle=False)).Control
    controller = Rover(source.copy()).Control
    for name in ("conv","conv2","lin2"):
        for a,b in zip(getattr(old_controller,name).parameters(),getattr(controller,name).parameters()):
            assert torch.equal(a,b),("Terrain cache invalid",name)
    assert np.array_equal(source[-7:],np.load(FIRST_RUN / "starting_candidate.npy",allow_pickle=False)[-7:])
    settings = {"source_identity":base.original.identity(source),"source_file_sha256":digest(source_path),
                "source":str(source_path),"source_metadata_sha256":digest(source_path.with_suffix(".json")),
                "old_dataset_sha256":previous["dataset_sha256"],"old_terrain_sha256":digest(FIRST_RUN / "terrain_inputs.npy"),
                "label_rule":"Same hybrid teacher: direct predictive aim within 44 units; four-step terrain teacher farther away",
                "collector_sha256":digest(Path(sys.modules[label_case.__module__].__file__)),
                "core_sha256":digest(Path(base.__file__)),"runner_sha256":digest(Path(__file__)),
                "arms":["old_only","own_journey_mix"],"mixture":"half old scenarios, half newly labelled source journeys",
                "checkpoints":args.checkpoints,"learning_rate":.0001,"truncation":16,
                "trainable_parameters":5321,"optimizer_state":"Fresh Adam per arm"}
    output = args.resume or args.output or base.PREDICTIVE_RESULTS / ("state_memory_expansion_"+datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%fZ"))
    if args.resume:
        assert json.loads((output / "settings.json").read_text())==settings
    else:
        output.mkdir(parents=True,exist_ok=False)
        save_json(output / "settings.json",settings);np.save(output / "starting_candidate.npy",source)
    print("Results:",output,flush=True)
    old_batch = base.padded(original_terrain,original_data)
    own_batch,own_data = collect(source,metadata,output,settings)
    if args.collect_only:
        print("Collection verified. Continue with --resume",output,flush=True)
        return
    snapshots = []
    for arm,batch in (("old_only",old_batch),("own_journey_mix",combine(old_batch,own_batch))):
        folder = output / arm;folder.mkdir(exist_ok=True)
        snapshots.extend(fit(source,batch,arm,folder,settings))
    finish(source,metadata,snapshots,output,settings,start,len(own_data["targets"]))


def finish(source,metadata,snapshots,output,settings,start,examples):
    """Evaluate every saved checkpoint and confirm only new record candidates."""
    cases = [(m,s) for m in range(6) for s in range(5)]
    def native(rover,m,s,record,unused):
        with torch.no_grad():
            return udp.run_single_scenario(rover,m,s,record)
    reference_rows = read_scores(base.ROOT / metadata["scores"])
    collection_candidate = np.load(base.INCUMBENTS / "best_collection_candidate.npy",allow_pickle=False)
    collection_rows = read_scores(base.INCUMBENTS / "scale_0.9/network.csv")
    entries = [("starting_winner",source,reference_rows,base.ROOT / metadata["routes"]),
               ("existing_collection_winner",collection_candidate,collection_rows,base.INCUMBENTS / "scale_0.9/network_routes.json")]
    checks = {}
    for folder,candidate,info in snapshots:
        name = f"{info['arm']}_{info['update']}"
        print("Actual journeys:",name,flush=True)
        rows = run_checkpointed(candidate,folder,cases,scenario_runner=native,result_prefix="network")
        checks[name] = verify_routes(rows,folder / "network_routes.json")
        entries.append((name,candidate,rows,folder / "network_routes.json"))
    results = [{"method":name,"fitness":float(np.mean([r['fitness'] for r in rows])),
                "collected":int(sum(r['collected'] for r in rows)),"candidate_fingerprint":fingerprint(candidate),
                "candidate":str((next(folder for folder,c,info in snapshots if fingerprint(c)==fingerprint(candidate)) / "candidate.npy").relative_to(output)) if name not in ("starting_winner","existing_collection_winner") else None}
               for name,candidate,rows,route in entries]
    winner = min(results,key=lambda row:row["fitness"])
    collection = max(results,key=lambda row:(row["collected"],-row["fitness"]))
    confirmations = {}
    for selected in (winner,collection):
        name = selected["method"]
        if name in ("starting_winner","existing_collection_winner") or name in confirmations:
            continue
        _,candidate,expected,route = next(e for e in entries if e[0]==name)
        folder = output / "confirmations" / name;folder.mkdir(parents=True,exist_ok=True)
        print("Independently confirming saved new record:",name,flush=True)
        rows = run_checkpointed(np.load(output / selected["candidate"],allow_pickle=False),folder,cases,scenario_runner=native,result_prefix="network")
        assert rows==expected,"New record did not reproduce per-case scores exactly"
        old_routes = json.loads(route.read_text());new_routes = json.loads((folder / "network_routes.json").read_text())
        assert old_routes==new_routes,"New record did not reproduce routes exactly"
        confirmations[name] = verify_routes(rows,folder / "network_routes.json")
    for filename,selected in (("best_candidate.npy",winner),("best_collection_candidate.npy",collection)):
        np.save(output / filename,next(e[1] for e in entries if e[0]==selected["method"]))
    result = {"complete":True,**settings,"results":results,"fitness_winner":winner["method"],
              "collection_winner":collection["method"],"own_journey_examples":examples,
              "route_checks":checks,"confirmations":confirmations,
              "evaluation_journeys":len(snapshots)*30,"confirmation_journeys":len(confirmations)*30,
              "minutes":(perf_counter()-start)/60,
              "verdict":"improved" if winner["fitness"]<results[0]["fitness"] else "no_fitness_improvement_within_budget",
              "note":"Known scenarios only. Recorded sensor inputs; model-generated memory during fitting. Fixed CNN, lin2, masks and mode-output row. No evaluation teacher override."}
    save_json(output / "summary.json",result)
    base.original.write_csv(output / "comparison.csv",results)
    base.original.write_csv(output / "scenario_comparison.csv",[{"method":name,**r} for name,c,rows,route in entries for r in rows])
    print(json.dumps(result,indent=2),flush=True)
    if sys.platform=="win32":
        import winsound
        winsound.MessageBeep()


if __name__=="__main__":
    main()
