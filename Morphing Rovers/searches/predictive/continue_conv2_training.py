"""Continue the saved fixed-CNN and conv2 Adam fits from 100 to 200/300 updates.

Load each arm's actual model and optimizer state. Keep the verified examples,
learning rate, loss and window sampler; continue the RNG schedule after the
original 100 batches. Evaluate only the new checkpoints on native journeys.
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

sys.path.insert(0,str(Path(__file__).resolve().parent))
import compare_convolutions_and_morph_requests as pilot

PARENT = pilot.base.PREDICTIVE_RESULTS/"cnn_morph_20261116_172446_297699Z"
METHODS = ("fixed_cnn","learn_conv2")
CHECKPOINTS = (200,300)
save_json,digest = pilot.save_json,pilot.digest


def restore(source,method,path,expected_candidate,expected_update):
    """Restore Adam's moments and update counters, not just network weights."""
    saved = torch.load(path,map_location="cpu",weights_only=True)
    assert saved["update"]==expected_update
    model = pilot.Student(pilot.Rover(source.copy()).Control,method)
    model.load_state_dict(saved["model"],strict=True)
    optimizer = torch.optim.Adam(model.trainable(),lr=.0001)
    optimizer.load_state_dict(copy.deepcopy(saved["optimizer"]))
    assert len(optimizer.param_groups)==1 and optimizer.param_groups[0]["lr"]==.0001
    assert len(optimizer.state)==len(model.trainable())
    for parameter in model.trainable():
        state = optimizer.state[parameter]
        assert int(state["step"].item())==expected_update
        assert state["exp_avg"].shape==state["exp_avg_sq"].shape==parameter.shape
        assert torch.isfinite(state["exp_avg"]).all() and torch.isfinite(state["exp_avg_sq"]).all()
    candidate,_ = pilot.export(source,model)
    assert np.array_equal(candidate,expected_candidate)
    return model,optimizer


def train(source,method,data,views,schedule,output,settings):
    parent = PARENT/"cnn"/method/"update_100"
    candidate = np.load(parent/"candidate.npy",allow_pickle=False)
    model,optimizer = restore(source,method,parent/"training_state.pt",candidate,100)
    folder = output/"cnn"/method;folder.mkdir(parents=True,exist_ok=True)
    save_json(folder/"restore_verification.json",{"model_export_matches_original_100":True,
              "all_adam_counters":100,"optimizer_tensors_finite":True,
              "optimizer_parameters":len(model.trainable()),"checkpoint_sha256":digest(parent/"training_state.pt")})
    first_batch = pilot.window_batch(schedule[100],data,views)
    history,snapshots = [],[]
    started = perf_counter()
    print(f"{method}: restored model and Adam state at update 100",flush=True)
    for update in range(101,max(CHECKPOINTS)+1):
        batch = pilot.window_batch(schedule[update-1],data,views)
        optimizer.zero_grad()
        raw = pilot.window_predictions(model,batch)
        loss = F.mse_loss(raw,batch[-1]);loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.trainable())
        torch.nn.utils.clip_grad_norm_(model.trainable(),settings["gradient_clip"],error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():
            for p in model.trainable():
                p.clamp_(-100,100)
        history.append({"update":update,"window_raw_mse":float(loss.detach())})
        if update%25==0:
            print(f"{method} update {update} | batch MSE {float(loss.detach()):.6f} | fit {perf_counter()-started:.1f}s",flush=True)
        if update in CHECKPOINTS:
            candidate,changes = pilot.export(source,model)
            if method=="learn_conv2":
                assert changes.get("conv2.weight",0)>0
                initial = pilot.Rover(np.load(parent/"candidate.npy",allow_pickle=False)).Control
                assert not torch.equal(initial.conv2.weight,model.conv2.weight)
            restored = pilot.Student(pilot.Rover(candidate.copy()).Control,method)
            with torch.no_grad():
                a,b = pilot.window_predictions(model,first_batch),pilot.window_predictions(restored,first_batch)
            assert torch.equal(a,b)
            checkpoint = folder/f"update_{update}";checkpoint.mkdir(exist_ok=True)
            path = checkpoint/"candidate.npy"
            if path.exists():
                assert np.array_equal(np.load(path,allow_pickle=False),candidate),"Continuation replay differs"
            else:
                np.save(path,candidate)
            torch.save({"model":model.state_dict(),"optimizer":optimizer.state_dict(),"update":update},checkpoint/"training_state.pt")
            restore(source,method,checkpoint/"training_state.pt",candidate,update)
            save_json(checkpoint/"fit.json",{"update":update,"additional_updates":update-100,
                      "changed_parameters_from_original_source":changes,"exported_predictions_match_exactly":True,
                      "all_adam_counters":update,"optimizer_state_reload_passed":True,
                      "first_new_window_raw_mse":float(F.mse_loss(a,first_batch[-1]))})
            snapshots.append((f"{method}_{update}",candidate,checkpoint))
    pilot.base.original.write_csv(folder/"training_history.csv",history)
    return snapshots


def finish(output,settings,snapshots,started):
    previous = json.loads((PARENT/"summary.json").read_text())
    results = [r.copy() for name in ("starting_27_collection","fixed_cnn_100","learn_conv2_100")
               for r in previous["results"] if r["method"]==name]
    for row in results:
        candidate = np.load(pilot.base.ROOT/row["candidate"],allow_pickle=False)
        assert pilot.fingerprint(candidate)==row["candidate_fingerprint"]
        rows = pilot.read_scores(pilot.base.ROOT/row["scores"])
        pilot.verify_routes(rows,pilot.base.ROOT/row["routes"])
        assert abs(np.mean([r["fitness"] for r in rows])-row["fitness"])<1e-12
        assert sum(r["collected"] for r in rows)==row["collected"]
    for name,candidate,folder in snapshots:
        results.append(pilot.evaluate(name,candidate,folder,output))
    best = min(results,key=lambda r:r["fitness"])
    collection = max(results,key=lambda r:(r["collected"],-r["fitness"]))
    confirmations,protected = {},{}
    old_names = {"starting_27_collection","fixed_cnn_100","learn_conv2_100"}
    for role,selected in (("fitness",best),("collection",collection)):
        name = selected["method"]
        if name in old_names:
            continue
        candidate = np.load(pilot.base.ROOT/selected["candidate"],allow_pickle=False)
        if name not in confirmations:
            repeated = pilot.evaluate(name,candidate,output/"confirmations"/name,output)
            assert pilot.read_scores(pilot.base.ROOT/repeated["scores"])==pilot.read_scores(pilot.base.ROOT/selected["scores"])
            assert json.loads((pilot.base.ROOT/repeated["routes"]).read_text())==json.loads((pilot.base.ROOT/selected["routes"]).read_text())
            confirmations[name] = repeated
        saved = pilot.base.ROOT/"baselines"/(f"best_conv2_continued_{selected['fitness']:.6f}".replace(".","_")+".npy")
        payload = (pilot.base.ROOT/selected["candidate"]).read_bytes()
        if saved.exists():
            assert saved.read_bytes()==payload
        else:
            saved.write_bytes(payload)
        save_json(saved.with_suffix(".json"),{"role":f"Verified {role} record after CNN Adam continuation",
                  "source":selected["candidate"],"scores":selected["scores"],"routes":selected["routes"],
                  "file_sha256":digest(saved),"candidate_fingerprint":selected["candidate_fingerprint"],
                  "mean_scenario_fitness":selected["fitness"],"collected":selected["collected"],
                  "confirmation":confirmations[name]["routes"],"confirmation_passed":True,
                  "method":name,"known_scenarios_only":True})
        protected[role] = str(saved.relative_to(pilot.base.ROOT)).replace("\\","/")
    # Old protected inputs must survive every training, evaluation and selection.
    for relative,expected in settings["protected_input_hashes"].items():
        assert digest(pilot.base.ROOT/relative)==expected
    for role,selected in (("fitness",best),("collection",collection)):
        np.save(output/f"best_{role}_candidate.npy",np.load(pilot.base.ROOT/selected["candidate"],allow_pickle=False))
    summary = {"complete":True,**settings,"results":results,"fitness_winner":best["method"],
               "collection_winner":collection["method"],"protected_candidates":protected,
               "new_evaluation_journeys":120,"new_confirmation_journeys":len(confirmations)*30,
               "minutes":(perf_counter()-started)/60,
               "note":"True continuation of each 100-update model and Adam state, identical new batches at updates 101-300. Recorded sensors, source memory at each 16-step window start, current-model memory inside the window. Only new checkpoints drive new evaluations. Known optimization scenarios only."}
    save_json(output/"summary.json",summary)
    pilot.base.original.write_csv(output/"comparison.csv",[{k:r[k] for k in ("method","fitness","collected","candidate_fingerprint")} for r in results])
    plot(output,summary)
    print(json.dumps({k:summary[k] for k in ("results","fitness_winner","collection_winner","minutes")},indent=2),flush=True)
    if sys.platform=="win32":
        import winsound
        winsound.MessageBeep()


def plot(output,summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(1,2,figsize=(13,5),layout="constrained")
    for method,label in (("fixed_cnn","Frozen CNN control"),("learn_conv2","Learn second convolution")):
        rows = sorted([r for r in summary["results"] if r["method"].startswith(method+"_")],key=lambda r:int(r["method"].rsplit("_",1)[1]))
        x = [int(r["method"].rsplit("_",1)[1]) for r in rows]
        axes[0].plot(x,[r["fitness"] for r in rows],"o-",label=label)
        axes[1].plot(x,[r["collected"] for r in rows],"o-",label=label)
    baseline = summary["results"][0]
    axes[0].axhline(baseline["fitness"],color="black",linestyle="--",label="Protected 27-collection rover")
    axes[1].axhline(baseline["collected"],color="black",linestyle="--")
    axes[0].set(title="Saved-NN fitness after true Adam continuation",xlabel="Total training updates",ylabel="Mean fitness (lower is better)")
    axes[1].set(title="Sample collections on complete journeys",xlabel="Total training updates",ylabel="Collected / 30",ylim=(0,31))
    axes[0].legend(fontsize=8);axes[1].legend(fontsize=8)
    fig.savefig(output/"conv2_continuation.png",dpi=140);plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--resume",type=Path,help="Replay continuation deterministically and reuse completed native case evaluations")
    args = parser.parse_args()
    if args.output and args.resume:
        parser.error("Use --output or --resume")
    started = perf_counter();torch.set_num_threads(1);torch.manual_seed(44)
    previous = json.loads((PARENT/"settings.json").read_text())
    assert digest(Path(pilot.__file__))==previous["runner_sha256"]==digest(PARENT/"runner_snapshot.py")
    assert digest(Path(pilot.base.__file__))==previous["core_sha256"]
    source = np.load(pilot.SOURCE,allow_pickle=False)
    assert pilot.base.original.identity(source)==previous["source_identity"]
    assert digest(pilot.SOURCE)==previous["source_sha256"]
    paths = (pilot.base.DATA/"training_examples.npz",pilot.OWN/"own_journey_examples.npz")
    assert digest(paths[0])==previous["old_data_sha256"] and digest(paths[1])==previous["own_data_sha256"]
    data = [pilot.expansion.load_data(path) for path in paths]
    schedule = pilot.make_schedule(data,max(CHECKPOINTS),previous["span"],previous["streams"])
    assert json.loads(json.dumps(schedule[:100]))==json.loads((PARENT/"window_schedule.json").read_text())
    protected = {}
    for path in sorted((pilot.base.ROOT/"baselines").glob("*.json")):
        metadata = json.loads(path.read_text())
        candidate = path.with_suffix(".npy")
        if "file_sha256" in metadata and candidate.exists():
            assert digest(candidate)==metadata["file_sha256"]
            protected[str(candidate.relative_to(pilot.base.ROOT)).replace("\\","/")] = digest(candidate)
    current = pilot.base.ROOT/"baselines/best_cnn_morph_2_314890.npy"
    assert np.array_equal(np.load(current,allow_pickle=False),np.load(PARENT/"cnn/learn_conv2/update_100/candidate.npy",allow_pickle=False))
    settings = {"parent":str(PARENT.relative_to(pilot.base.ROOT)).replace("\\","/"),
                "parent_settings_sha256":digest(PARENT/"settings.json"),"runner_sha256":digest(Path(__file__)),
                "pilot_runner_sha256":digest(Path(pilot.__file__)),"core_sha256":digest(Path(pilot.base.__file__)),
                "source_identity":previous["source_identity"],"old_data_sha256":digest(paths[0]),"own_data_sha256":digest(paths[1]),
                "checkpoint_sha256":{name:digest(PARENT/"cnn"/name/"update_100/training_state.pt") for name in METHODS},
                "protected_input_hashes":protected,"methods":list(METHODS),"start_update":100,"checkpoints":list(CHECKPOINTS),
                "learning_rate":previous["learning_rate"],"gradient_clip":previous["gradient_clip"],
                "span":previous["span"],"streams":previous["streams"],"sampling_seed":previous["sampling_seed"],
                "old_schedule_prefix_matches":True,"label_rule":previous["label_rule"]}
    output = args.resume or args.output or pilot.base.PREDICTIVE_RESULTS/("conv2_continuation_"+datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%fZ"))
    if args.resume:
        saved_settings = json.loads((output/"settings.json").read_text())
        # New records created by this same run can coexist with its original inputs.
        settings["protected_input_hashes"] = saved_settings["protected_input_hashes"]
        assert settings==saved_settings
    else:
        output.mkdir(parents=True,exist_ok=False)
        save_json(output/"settings.json",settings)
        (output/"runner_snapshot.py").write_bytes(Path(__file__).read_bytes())
    save_json(output/"window_schedule.json",schedule)
    print("Results:",output,flush=True)
    views = []
    for name,collector in (("old",pilot.base.WORKING_BASELINE),("own",pilot.SOURCE)):
        meta = json.loads(collector.with_suffix(".json").read_text())
        views.append(pilot.cache_views(np.load(collector,allow_pickle=False),data[len(views)],meta,PARENT/"inputs"/name))
    snapshots = []
    for method in METHODS:
        snapshots.extend(train(source,method,data,views,schedule,output,settings))
    finish(output,settings,snapshots,started)


if __name__=="__main__":
    main()
