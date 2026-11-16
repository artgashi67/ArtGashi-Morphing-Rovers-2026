"""Portable 300-to-1000-update CNN continuation with fresh environment controls.

Build an immutable upload snapshot with --make-package NEW.zip. On Kaggle,
--bundle INPUTS --output RESULTS restores both 300-update Adam checkpoints.
Only new batches are trained; all selection uses fresh native-runtime scores.
"""
import argparse
import hashlib
import io
import json
import shutil
import sys
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0,str(Path(__file__).resolve().parent))
import continue_conv2_training as continuation

pilot = continuation.pilot
ROOT = pilot.base.ROOT
LATEST = pilot.base.PREDICTIVE_RESULTS/"conv2_continuation_20261116_180713_830703Z"
METHODS = ("fixed_cnn","learn_conv2")
save_json = pilot.save_json


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda:stream.read(8*1024*1024),b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_package(destination):
    if destination.exists():
        raise FileExistsError(f"Existing snapshot preserved: {destination}")
    previous = json.loads((LATEST/"summary.json").read_text())
    assert previous["complete"] and previous["fitness_winner"]=="learn_conv2_300"
    source = np.load(pilot.SOURCE,allow_pickle=False)
    info = {"schema":1,"start_update":300,"methods":list(METHODS),
            "default_checkpoints":[500,750,1000],"learning_rate":.0001,"gradient_clip":1.,
            "span":16,"streams":8,"seed":44,"label_rule":previous["label_rule"],
            "source_identity":pilot.base.original.identity(source),
            "local_history":[r for r in previous["results"] if r["method"] in ("starting_27_collection","fixed_cnn_300","learn_conv2_300")],
            "note":"Local scores are historical only. Re-evaluate all starting references in the Kaggle runtime. Same saved examples and teacher labels; no new teacher collection."}
    files = {path.relative_to(ROOT).as_posix():path for path in
             [ROOT/"morphing_udp.py",*sorted((ROOT/"data").rglob("*")),*sorted((ROOT/"searches").rglob("*.py"))] if path.is_file()}
    prefix = "conv2_resume_inputs/"
    files[prefix+"source.npy"] = pilot.SOURCE
    for method in METHODS:
        folder = LATEST/"cnn"/method/"update_300"
        for name in ("candidate.npy","training_state.pt"):
            files[prefix+method+"/"+name] = folder/name
        expected = np.load(folder/"candidate.npy",allow_pickle=False)
        continuation.restore(source,method,folder/"training_state.pt",expected,300)
    for name,path in (("old_examples.npz",pilot.base.DATA/"training_examples.npz"),
                      ("own_examples.npz",pilot.OWN/"own_journey_examples.npz"),
                      ("schedule_300.json",LATEST/"window_schedule.json")):
        files[prefix+name] = path
    # Match the native 89x89 scalar/tensor kernels, including scalar tail pixels.
    # A 1-D division can round a few values differently from the native 2-D view.
    palette = np.stack([(torch.full((89,89),float(value))/255.).numpy() for value in range(-255,256)])
    info["landscapes_sha256"] = {}
    for name in ("old","own"):
        folder = continuation.PARENT/"inputs"/name
        expected = json.loads((folder/"verification.json").read_text())["sha256"]
        assert sha(folder/"landscapes.npy")==expected
        images = np.load(folder/"landscapes.npy",mmap_mode="r",allow_pickle=False)
        for first in range(0,len(images),64):
            original = images[first:first+64]
            codes = np.rint(original*255).astype(np.int16)+255
            reconstructed = palette[codes,np.arange(89).reshape(1,1,89,1),np.arange(89).reshape(1,1,1,89)]
            assert np.array_equal(reconstructed,original),"Lossless terrain palette check failed"
        info["landscapes_sha256"][name] = expected
    palette_stream = io.BytesIO()
    np.save(palette_stream,palette,allow_pickle=False)
    raw_palette = palette_stream.getvalue()
    raw_info = json.dumps(info,indent=2).encode("utf-8")
    manifest = {name:sha(path) for name,path in files.items()}
    manifest[prefix+"inputs.json"] = hashlib.sha256(raw_info).hexdigest()
    manifest[prefix+"terrain_palette.npy"] = hashlib.sha256(raw_palette).hexdigest()
    destination.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(destination,"w",compression=zipfile.ZIP_DEFLATED) as archive:
        for index,(name,path) in enumerate(files.items(),1):
            archive.write(path,name)
            if path.stat().st_size>100_000_000:
                print("Packaged terrain images:",name,flush=True)
        archive.writestr(prefix+"inputs.json",raw_info)
        archive.writestr(prefix+"terrain_palette.npy",raw_palette)
        archive.writestr("package_manifest.json",json.dumps(manifest,indent=2))
    with zipfile.ZipFile(destination) as archive:
        assert archive.testzip() is None
    print(f"Prepared {destination} ({destination.stat().st_size/1e6:.1f} MB)",flush=True)


def rebuild_views(bundle,data,info,cache):
    """Rebuild exact original CNN views from integer maps and a float32 palette."""
    from morphing_udp import VIEW_LEFT, VIEW_RIGHT
    palette = np.load(bundle/"terrain_palette.npy",allow_pickle=False)
    assert palette.shape==(511,89,89) and palette.dtype==np.float32
    cache.mkdir(parents=True,exist_ok=True)
    result = []
    for name,arrays in zip(("old","own"),data):
        path = cache/(name+"_landscapes.npy")
        expected = info["landscapes_sha256"][name]
        if not path.exists() or sha(path)!=expected:
            images = np.lib.format.open_memmap(path,mode="w+",dtype=np.float32,shape=(len(arrays["targets"]),1,89,89))
            maps = [image.numpy() for image in pilot.udp.env.heightmaps]
            for index,(position,case) in enumerate(zip(arrays["positions"],arrays["case_ids"])):
                col,row = np.rint(position).astype(int)
                patch = maps[int(case)//5][row-VIEW_LEFT:row+VIEW_RIGHT,col-VIEW_LEFT:col+VIEW_RIGHT]
                assert patch.shape==(89,89)
                differences = patch-patch[VIEW_LEFT,VIEW_LEFT]
                codes = differences.astype(np.int16)+255
                assert np.all(codes>=0) and np.all(codes<=510)
                assert np.array_equal(differences,codes.astype(np.float32)-255)
                images[index,0] = palette[codes,np.arange(89)[:,None],np.arange(89)[None,:]]
            images.flush();del images
            assert sha(path)==expected,"Rebuilt training arrays differ: map decoding or reconstruction changed"
            print("Lossless terrain cache rebuilt and verified:",name,flush=True)
        result.append(np.load(path,mmap_mode="r",allow_pickle=False))
    return result


def validate_bundle(bundle,cache=None):
    project = bundle.parent
    manifest = json.loads((project/"package_manifest.json").read_text())
    for relative,expected in manifest.items():
        path = project/relative
        assert path.is_file() and sha(path)==expected,f"Package differs: {relative}"
    info = json.loads((bundle/"inputs.json").read_text())
    assert info["schema"]==1 and info["start_update"]==300 and info["methods"]==list(METHODS)
    source = np.load(bundle/"source.npy",allow_pickle=False)
    identity = pilot.base.original.identity(source)
    # Runtime versions may differ. Source code and source chromosome may not.
    for key in ("candidate_fingerprint","source_hashes"):
        assert identity[key]==info["source_identity"][key]
    data = [pilot.expansion.load_data(bundle/(name+"_examples.npz")) for name in ("old","own")]
    cache = cache or Path(tempfile.gettempdir())/"conv2_training_cache"/sha(bundle/"inputs.json")[:16]
    views = rebuild_views(bundle,data,info,cache)
    for arrays,images in zip(data,views):
        assert images.shape==(len(arrays["targets"]),1,89,89)
        assert np.isfinite(images).all() and np.isfinite(arrays["targets"]).all()
        assert np.max(abs(arrays["targets"]))<=1
    schedule = pilot.make_schedule(data,300,info["span"],info["streams"])
    assert json.loads(json.dumps(schedule))==json.loads((bundle/"schedule_300.json").read_text())
    checks = {}
    batch = pilot.window_batch(schedule[-1],data,views)
    for method in METHODS:
        folder = bundle/method
        candidate = np.load(folder/"candidate.npy",allow_pickle=False)
        model,optimizer = continuation.restore(source,method,folder/"training_state.pt",candidate,300)
        with torch.no_grad():
            raw = pilot.window_predictions(model,batch)
        assert torch.isfinite(raw).all()
        # Compare one source-memory step with the native full controller.
        landscapes,states,memory,_ = batch
        controller = pilot.Rover(candidate.copy()).Control
        with torch.no_grad():
            native = controller(landscapes[:,0],states[:,0],memory)
            _,features = model.step(model.encode(landscapes[:,0]),states[:,0],memory)
        error = float((features-native[2]).abs().max())
        assert error<1e-5
        checks[method] = {"all_adam_counters":300,"export_matches_saved_candidate":True,
                          "native_feature_error":error,"candidate_fingerprint":pilot.fingerprint(candidate)}
    return info,source,data,views,checks


def evaluate(name,candidate,folder,output):
    folder.mkdir(parents=True,exist_ok=True)
    path = folder/"candidate.npy"
    if path.exists():
        assert np.array_equal(np.load(path,allow_pickle=False),candidate)
    else:
        np.save(path,candidate)
    print("Actual native NN journeys:",name,flush=True)
    rows = pilot.run_checkpointed(candidate,folder,[(m,s) for m in range(6) for s in range(5)],
                                  scenario_runner=pilot.native,result_prefix="network")
    result = {"method":name,"fitness":float(np.mean([r["fitness"] for r in rows])),
              "collected":int(sum(r["collected"] for r in rows)),"candidate_fingerprint":pilot.fingerprint(candidate),
              "candidate":path.relative_to(output).as_posix(),"scores":(folder/"network.csv").relative_to(output).as_posix(),
              "routes":(folder/"network_routes.json").relative_to(output).as_posix(),
              "route_verification":pilot.verify_routes(rows,folder/"network_routes.json")}
    save_json(folder/"result.json",result)
    print(f"{name}: fitness {result['fitness']:.9f} | {result['collected']}/30",flush=True)
    update_best(output)
    return result


def results_so_far(output):
    return [json.loads(path.read_text()) for category in ("references","cnn") for path in sorted((output/category).rglob("result.json"))]


def update_best(output):
    rows = results_so_far(output)
    for role,selected in (("fitness",min(rows,key=lambda r:r["fitness"])),
                          ("collection",max(rows,key=lambda r:(r["collected"],-r["fitness"])))):
        shutil.copyfile(output/selected["candidate"],output/f"best_{role}_candidate.npy")
        save_json(output/f"best_{role}.json",{**selected,"independent_repeat_confirmed":False})


def save_working(path,model,optimizer,update,source):
    candidate,_ = pilot.export(source,model)
    temporary = path.with_suffix(".tmp")
    torch.save({"model":model.state_dict(),"optimizer":optimizer.state_dict(),"update":update,
                "candidate":torch.from_numpy(candidate.copy())},temporary)
    temporary.replace(path)


def train(method,bundle,source,data,views,schedule,checkpoints,output,resume):
    folder = output/"cnn"/method;folder.mkdir(parents=True,exist_ok=True)
    start = 300
    parent = bundle/method
    expected = np.load(parent/"candidate.npy",allow_pickle=False)
    path = parent/"training_state.pt"
    working = folder/"working_state.pt"
    if resume and working.exists():
        saved = torch.load(working,map_location="cpu",weights_only=True)
        start = int(saved["update"])
        assert 300<=start<=max(checkpoints)
        expected,path = saved["candidate"].numpy(),working
    model,optimizer = continuation.restore(source,method,path,expected,start)
    print(f"{method}: resumed model and Adam at {start}",flush=True)
    history_file = folder/"training_history.csv"
    history = []
    if history_file.exists():
        import csv
        with history_file.open(newline="") as stream:
            history = [r for r in csv.DictReader(stream) if int(r["update"])<=start]
    # Complete any evaluation interrupted after a checkpoint was saved.
    for update in checkpoints:
        checkpoint = folder/f"update_{update}"
        if update<=start:
            if not (checkpoint/"candidate.npy").exists():
                assert update==start,"An earlier saved checkpoint is missing"
                checkpoint.mkdir(exist_ok=True)
                candidate,changes = pilot.export(source,model)
                np.save(checkpoint/"candidate.npy",candidate)
                shutil.copyfile(working,checkpoint/"training_state.pt")
                save_json(checkpoint/"fit.json",{"update":update,"recovered_after_interruption":True,
                          "changed_parameters":changes,"adam_counters":update})
            evaluate(f"{method}_{update}",np.load(checkpoint/"candidate.npy",allow_pickle=False),checkpoint,output)
    for update in range(start+1,max(checkpoints)+1):
        batch = pilot.window_batch(schedule[update-1],data,views)
        optimizer.zero_grad()
        raw = pilot.window_predictions(model,batch)
        loss = F.mse_loss(raw,batch[-1]);loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.trainable())
        torch.nn.utils.clip_grad_norm_(model.trainable(),1.,error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():
            for parameter in model.trainable():
                parameter.clamp_(-100,100)
        history.append({"update":update,"window_raw_mse":float(loss.detach())})
        if update%50==0 or update in checkpoints:
            save_working(working,model,optimizer,update,source)
            pilot.base.original.write_csv(history_file,history)
            print(f"{method} update {update} | batch MSE {float(loss.detach()):.6f}",flush=True)
        if update in checkpoints:
            candidate,changes = pilot.export(source,model)
            restored = pilot.Student(pilot.Rover(candidate.copy()).Control,method)
            with torch.no_grad():
                assert torch.equal(pilot.window_predictions(model,batch),pilot.window_predictions(restored,batch))
            checkpoint = folder/f"update_{update}";checkpoint.mkdir(exist_ok=True)
            np.save(checkpoint/"candidate.npy",candidate)
            shutil.copyfile(working,checkpoint/"training_state.pt")
            continuation.restore(source,method,checkpoint/"training_state.pt",candidate,update)
            save_json(checkpoint/"fit.json",{"update":update,"additional_updates":update-300,
                      "changed_parameters":changes,"exported_predictions_match_exactly":True,"adam_counters":update})
            evaluate(f"{method}_{update}",candidate,checkpoint,output)


def finish(output,settings,started):
    rows = results_so_far(output)
    winners = {"fitness":min(rows,key=lambda r:r["fitness"]),
               "collection":max(rows,key=lambda r:(r["collected"],-r["fitness"]))}
    confirmed = {}
    for role,selected in winners.items():
        name = selected["method"]
        if name not in confirmed:
            candidate = np.load(output/selected["candidate"],allow_pickle=False)
            repeat = evaluate(name,candidate,output/"confirmations"/name,output)
            assert pilot.read_scores(output/repeat["scores"])==pilot.read_scores(output/selected["scores"])
            assert json.loads((output/repeat["routes"]).read_text())==json.loads((output/selected["routes"]).read_text())
            confirmed[name] = repeat
    for role,selected in winners.items():
        save_json(output/f"best_{role}.json",{**selected,"independent_repeat_confirmed":True,
                  "confirmation_routes":confirmed[selected["method"]]["routes"]})
    summary = {"complete":True,**settings,"results":rows,
               "fitness_winner":winners["fitness"]["method"],"collection_winner":winners["collection"]["method"],
               "new_evaluation_journeys":30*len(rows),"confirmation_journeys":30*len(confirmed),
               "minutes":(perf_counter()-started)/60,
               "note":"All scores used for selection are freshly evaluated in this environment, including the 300-update references. Local history is provenance only. All 30 known optimization scenarios, no teacher overrides."}
    save_json(output/"summary.json",summary)
    pilot.base.original.write_csv(output/"comparison.csv",[{k:r[k] for k in ("method","fitness","collected","candidate_fingerprint")} for r in rows])
    print(json.dumps({"winners":winners,"minutes":summary["minutes"]},indent=2),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--make-package",type=Path)
    parser.add_argument("--bundle",type=Path)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--resume",type=Path)
    parser.add_argument("--check-only",action="store_true")
    parser.add_argument("--checkpoints",type=int,nargs="+",default=[500,750,1000])
    args = parser.parse_args()
    torch.set_num_threads(1);torch.manual_seed(44)
    if args.make_package:
        make_package(args.make_package);return
    if not args.bundle or bool(args.output)==bool(args.resume) and not args.check_only:
        parser.error("Use --bundle INPUTS and exactly one of --output NEW or --resume EXISTING")
    assert args.checkpoints==sorted(set(args.checkpoints)) and min(args.checkpoints)>300
    started = perf_counter()
    bundle = args.bundle.resolve()
    info,source,data,views,checks = validate_bundle(bundle)
    print("Setup OK: package hashes, 300-update models, Adam states, image caches and sampler prefix verified.",flush=True)
    if args.check_only:
        print(json.dumps(checks,indent=2),flush=True);return
    output = (args.resume or args.output).resolve()
    settings = {"created_from":"300-update saved Adam checkpoints","package_manifest_sha256":sha(bundle.parent/"package_manifest.json"),
                "inputs_sha256":sha(bundle/"inputs.json"),"runner_sha256":sha(Path(__file__)),
                "torch_version":str(torch.__version__),"numpy_version":np.__version__,"device":"cpu",
                "start_update":300,"checkpoints":args.checkpoints,"learning_rate":.0001,"span":16,"streams":8,"seed":44,
                "label_rule":info["label_rule"],"initial_verification":checks}
    if args.resume:
        assert json.loads((output/"settings.json").read_text())==settings,"Resume requires the same package, runtime and settings"
    else:
        output.mkdir(parents=True,exist_ok=False);save_json(output/"settings.json",settings)
        save_json(output/"local_history_not_used_for_selection.json",info["local_history"])
        (output/"runner_snapshot.py").write_bytes(Path(__file__).read_bytes())
    references = [("original_27_reference",source)] + [(method+"_300",np.load(bundle/method/"candidate.npy",allow_pickle=False)) for method in METHODS]
    for name,candidate in references:
        evaluate(name,candidate,output/"references"/name,output)
    schedule = pilot.make_schedule(data,max(args.checkpoints),16,8)
    assert json.loads(json.dumps(schedule[:300]))==json.loads((bundle/"schedule_300.json").read_text())
    save_json(output/"window_schedule.json",schedule)
    for method in METHODS:
        train(method,bundle,source,data,views,schedule,args.checkpoints,output,bool(args.resume))
    finish(output,settings,started)


if __name__=="__main__":
    main()
