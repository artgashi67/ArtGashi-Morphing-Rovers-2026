"""Adapt steering/state/memory to changed masks with a matched original-mask control.

Teacher advice labels unchanged native journeys. Every exported checkpoint drives
the original simulator on all 30 cases. Collection count takes priority, followed
by lower mean fitness. Completion requires a native saved NN with 30/30 and <=2.10.
"""
import argparse
import hashlib
import json
import sys
from datetime import datetime,timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

SEARCHES=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(SEARCHES),str(SEARCHES/"masks"),str(Path(__file__).resolve().parent)]
from _paths import ROOT,BASELINES,PREDICTIVE_RESULTS
import compare_state_memory_steering as base
import compare_convolutions_and_morph_requests as pilot
from compare_all_mask_blends import fingerprint,read_scores,run_checkpointed
from test_merged_sigmoid_scales import verify_routes
from terrain_lookahead_teacher import choose_turn
from train_predictive_all_scenarios import predictive_steering
from morphing_udp import Rover,udp,SCENARIO_POSITIONS,velocity_function,VIEW_LEFT,VIEW_RIGHT

SOURCE=BASELINES/"best_conv2_kaggle_2_300927.npy"


def save_json(path,value):path.write_text(json.dumps(value,indent=2)+"\n",encoding="utf-8")
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def collect(source,folder,expected=None):
    """Capture exact fixed-CNN features and current-physics advice in one replay."""
    folder.mkdir(parents=True,exist_ok=True)
    def scenario(rover,m,s,record,unused):
        target=SCENARIO_POSITIONS[m][s][2:4]
        lists={k:[] for k in ("terrain","states","input_memories","features","targets","commands",
                              "positions","headings","patches","factors","active")}
        terrain=[None]
        def capture(module,inputs,value):terrain[0]=value.detach().reshape(40).numpy().copy()
        def observe(controller,inputs,output):
            mode,command,memory=output
            position=rover.position.detach().clone()
            heading,cooldown,current=float(rover.angle),int(rover.cooldown),int(rover.current_mode)
            _,patch=udp.env.extract_local_view(position,heading,m)
            factors=[float(velocity_function(mask,patch)) for mask in rover.form_masks]
            distance=target-position
            advice=(predictive_steering(distance.numpy(),heading,factors[current]) if float(distance.norm())<=44 else
                    choose_turn(rover,inputs[0],target.numpy(),m,bool(mode.item()>0),4))
            assert torch.equal(rover.position,position)
            assert (float(rover.angle),int(rover.cooldown),int(rover.current_mode))==(heading,cooldown,current)
            values={"terrain":terrain[0],"states":inputs[1].detach().reshape(9).numpy().copy(),
                    "input_memories":inputs[2].detach().reshape(40).numpy().copy(),
                    "features":memory.detach().reshape(40).numpy().copy(),"targets":advice,"commands":float(command.item()),
                    "positions":position.numpy().copy(),"headings":heading,"patches":patch.numpy().copy(),
                    "factors":factors,"active":current}
            for key,value in values.items():lists[key].append(value)
            return None
        handles=[rover.Control.lin2.register_forward_hook(capture),rover.Control.register_forward_hook(observe)]
        try:result=pilot.native(rover,m,s,record,unused)
        finally:
            for handle in handles:handle.remove()
        arrays={k:np.asarray(v,dtype=np.int64 if k=="active" else np.float32) for k,v in lists.items()}
        assert all(np.isfinite(a).all() for a in arrays.values())
        path=folder/f"examples_{m}_{s}.npz"
        np.savez_compressed(path,**arrays)
        save_json(folder/f"examples_{m}_{s}.json",{"sha256":digest(path),"source":fingerprint(source),"examples":len(arrays["targets"])})
        return result
    rows=run_checkpointed(source,folder,[(m,s) for m in range(6) for s in range(5)],scenario_runner=scenario,result_prefix="network")
    verify_routes(rows,folder/"network_routes.json")
    if expected:
        assert rows==read_scores(ROOT/expected["scores"])
        assert json.loads((folder/"network_routes.json").read_text())==json.loads((ROOT/expected["routes"]).read_text())
    pieces=[]
    for case in range(30):
        m,s=divmod(case,5);path=folder/f"examples_{m}_{s}.npz"
        check=json.loads(path.with_suffix(".json").read_text())
        assert check["sha256"]==digest(path) and check["source"]==fingerprint(source)
        with np.load(path,allow_pickle=False) as saved:data={k:saved[k].copy() for k in saved.files}
        assert len(data["targets"])==check["examples"]
        data["case_ids"]=np.full(check["examples"],case,dtype=np.int64);pieces.append(data)
    data={k:np.concatenate([p[k] for p in pieces]) for k in pieces[0]}
    np.savez_compressed(folder/"training_examples.npz",**data)
    return rows,data


def terrain_view(position,case):
    m=int(case)//5
    col=int(np.round(position[0]));row=udp.env.heightmap_sizes[m][0]-int(np.round(position[1]))
    heights=udp.env.heightmaps[m][row-VIEW_LEFT:row+VIEW_RIGHT,col-VIEW_LEFT:col+VIEW_RIGHT]
    assert heights.shape==(89,89)
    return ((heights-heights[VIEW_LEFT,VIEW_LEFT])/255.).unsqueeze(0)


def batch_at(data,design,span=16,images=False):
    arrays={name:np.zeros((len(design),span,width),np.float32) for name,width in (("terrain",40),("states",9))}
    memory=np.zeros((len(design),40),np.float32)
    targets=np.zeros((len(design),span),np.float32);valid=np.zeros_like(targets)
    views=torch.zeros(len(design),span,1,89,89) if images else None
    for stream,(case,fraction) in enumerate(design):
        indices=np.flatnonzero(data["case_ids"]==case);length=min(span,len(indices))
        first=min(int(fraction*(len(indices)-length+1)),len(indices)-length)
        take=indices[first:first+length]
        for key in arrays:arrays[key][stream,:length]=data[key][take]
        if images:
            for t,index in enumerate(take):views[stream,t]=terrain_view(data["positions"][index],case)
        memory[stream]=data["input_memories"][take[0]]
        targets[stream,:length]=data["targets"][take]
        valid[stream,:length]=1/length
    batch=(*(torch.from_numpy(arrays[k]) for k in ("terrain","states")),torch.from_numpy(memory),
           torch.from_numpy(targets),torch.from_numpy(valid)/len(design))
    return (*batch,views) if images else batch


def predictions(model,batch):
    terrain,states,memory,targets,weights=batch[:5]
    if len(batch)==6:
        streams,span=targets.shape
        terrain=model.encode(batch[5].reshape(-1,1,89,89)).reshape(streams,span,40)
    outputs=[]
    for t in range(targets.shape[1]):
        raw,memory=model.step(terrain[:,t],states[:,t],memory)
        outputs.append(raw)
    return torch.stack(outputs,dim=1)


def training_audit(source,data,model,folder):
    ids=np.linspace(0,len(data["targets"])-1,64,dtype=int)
    with torch.no_grad():
        terrain=torch.from_numpy(data["terrain"][ids])
        image_error=0.
        if hasattr(model,"encode"):
            views=torch.stack([terrain_view(data["positions"][i],data["case_ids"][i]) for i in ids])
            encoded=model.encode(views)
            image_error=float((encoded-terrain).abs().max())
            assert image_error<2e-5,image_error
            terrain=encoded
        raw,features=model.step(terrain,torch.from_numpy(data["states"][ids]),torch.from_numpy(data["input_memories"][ids]))
        feature_error=float((features-torch.from_numpy(data["features"][ids])).abs().max())
        command_error=float((raw.clamp(-1,1)-torch.from_numpy(data["commands"][ids])).abs().max())
    assert max(feature_error,command_error)<2e-5,(feature_error,command_error)
    exporter=pilot.export if hasattr(model,"encode") else base.export
    exported,changes=exporter(source,model)
    assert np.array_equal(exported,source) and not changes
    count=sum(p.numel() for p in model.trainable())
    assert count==(7385 if hasattr(model,"encode") else 5321)
    save_json(folder/"training_audit.json",{"cached_native_feature_error":feature_error,
              "cached_command_error":command_error,"image_reconstruction_feature_error":image_error,
              "initial_export_exact":True,"trainable_parameters":count})


def result_from_collection(name,candidate,folder,rows):
    path=folder/"candidate.npy";np.save(path,candidate)
    return {"method":name,"fitness":float(np.mean([r["fitness"] for r in rows])),"collected":sum(r["collected"] for r in rows),
            "candidate_fingerprint":fingerprint(candidate),"candidate":path.relative_to(ROOT).as_posix(),
            "scores":(folder/"network.csv").relative_to(ROOT).as_posix(),"routes":(folder/"network_routes.json").relative_to(ROOT).as_posix()}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mask-candidates",type=Path,nargs="+",required=True)
    parser.add_argument("--checkpoints",type=int,nargs="+",default=[100,300])
    parser.add_argument("--output",type=Path);parser.add_argument("--resume",type=Path)
    parser.add_argument("--reference-study",type=Path,help="Reuse a completed same-source original-mask control instead of repeating it")
    parser.add_argument("--source",type=Path,default=SOURCE)
    parser.add_argument("--learn-conv2",action="store_true",help="Also adapt the second convolution using reconstructed native terrain views")
    parser.add_argument("--control-observations",type=Path,help="Reuse verified same-runtime native control observations")
    args=parser.parse_args()
    if args.output and args.resume:parser.error("Use --output or --resume")
    assert args.checkpoints==sorted(set(args.checkpoints)) and min(args.checkpoints)>0
    started=perf_counter();torch.set_num_threads(1);torch.manual_seed(44)
    source_path=args.source.resolve()
    source=np.load(source_path,allow_pickle=False);meta=json.loads(source_path.with_suffix(".json").read_text())
    assert digest(source_path)==meta["file_sha256"] and fingerprint(source)==meta["candidate_fingerprint"]
    assert meta["torch_version"]==str(torch.__version__) and meta["numpy_version"]==np.__version__
    target=json.loads((ROOT/"docs/project_target.json").read_text())
    mask_paths=[p.resolve() for p in args.mask_candidates]
    arms=[(f"mask_set_{i+1}",np.load(path,allow_pickle=False)) for i,path in enumerate(mask_paths)]
    if not args.reference_study:arms.append(("original_masks",source))
    for name,candidate in arms:
        assert np.array_equal(candidate[484:],source[484:])
        assert np.array_equal(candidate,np.asarray(Rover(candidate.copy()).chromosome))
    rng=np.random.default_rng(44)
    schedule=[[(int(rng.integers(30)),float(rng.random())) for _ in range(8)] for _ in range(max(args.checkpoints))]
    settings={"source":source_path.relative_to(ROOT).as_posix(),"source_fingerprint":fingerprint(source),
              "mask_candidates":[p.relative_to(ROOT).as_posix() for p in mask_paths],"checkpoints":args.checkpoints,
              "torch_version":str(torch.__version__),"numpy_version":np.__version__,"learning_rate":.0001,
              "seed":44,"span":16,"streams":8,"trainable_parameters":7385 if args.learn_conv2 else 5321,
              "learn_conv2":args.learn_conv2,
              "label_rule":"direct predictive within 44 units; four-step terrain teacher otherwise, current masks and state",
              "target":target,"source_hashes":{p.relative_to(ROOT).as_posix():digest(p) for p in (
                  Path(__file__),source_path,source_path.with_suffix(".json"),ROOT/"morphing_udp.py",ROOT/"docs/project_target.json",
                  Path(base.__file__),Path(pilot.__file__),SEARCHES/"masks/compare_all_mask_blends.py",
                  SEARCHES/"predictive/terrain_lookahead_teacher.py",SEARCHES/"predictive/train_predictive_all_scenarios.py",*mask_paths)}}
    if args.control_observations:
        observed=args.control_observations.resolve()
        progress=json.loads((observed/"progress.json").read_text())
        assert progress["candidate_fingerprint"]==fingerprint(source) and len(progress["rows"])==30
        settings["control_observations"]=observed.relative_to(ROOT).as_posix()
        files=[*observed.glob("examples_*.npz"),observed/"network.csv",observed/"network_routes.json"]
        settings["source_hashes"].update({p.relative_to(ROOT).as_posix():digest(p) for p in files})
    reused_controls=[]
    if args.reference_study:
        previous=args.reference_study.resolve()
        old=json.loads((previous/"settings.json").read_text())
        finished=json.loads((previous/"summary.json").read_text())
        assert finished["complete"]
        assert args.learn_conv2==old.get("learn_conv2",False)
        for key in ("source_fingerprint","checkpoints","torch_version","numpy_version","learning_rate","seed","span","streams","trainable_parameters","label_rule","target"):
            assert settings[key]==old[key],key
        assert schedule==json.loads((previous/"window_schedule.json").read_text())
        for key,value in old["source_hashes"].items():
            if key in settings["source_hashes"] and key != Path(__file__).relative_to(ROOT).as_posix():
                assert settings["source_hashes"][key]==value,key
        reused_controls=[r for r in finished["results"] if r["method"].startswith("original_masks_")]
        assert len(reused_controls)==len(args.checkpoints)+1
        reused_files=[previous/"settings.json",previous/"summary.json",previous/"window_schedule.json"]
        for row in reused_controls:
            candidate=np.load(ROOT/row["candidate"],allow_pickle=False)
            assert np.array_equal(candidate[:484],source[:484])
            assert fingerprint(candidate)==row["candidate_fingerprint"]
            scores=read_scores(ROOT/row["scores"]);verify_routes(scores,ROOT/row["routes"])
            reused_files.extend(ROOT/row[key] for key in ("candidate","scores","routes"))
        settings["control_reused_from"]=previous.relative_to(ROOT).as_posix()
        settings["source_hashes"].update({p.relative_to(ROOT).as_posix():digest(p) for p in reused_files})
    output=(args.resume or args.output or PREDICTIVE_RESULTS/("joint_adaptation_"+datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%fZ"))).resolve()
    if args.resume:assert json.loads((output/"settings.json").read_text())==settings
    else:
        output.mkdir(parents=True,exist_ok=False);save_json(output/"settings.json",settings)
        (output/"runner_snapshot.py").write_bytes(Path(__file__).read_bytes())
    save_json(output/"window_schedule.json",schedule)
    print("Results:",output,flush=True)
    reference={"method":"protected_reference","fitness":meta["mean_scenario_fitness"],"collected":meta["collected"],
               "candidate_fingerprint":fingerprint(source),"candidate":settings["source"],"scores":meta["scores"],"routes":meta["routes"]}
    results=[reference,*reused_controls];confirmed={};goal=False
    def qualifies(row):return row["collected"]==target["required_collected_samples"] and row["fitness"]<=target["maximum_mean_fitness"]
    def confirm(row):
        key=row["candidate_fingerprint"]
        if key not in confirmed:
            candidate=np.load(ROOT/row["candidate"],allow_pickle=False)
            repeated=pilot.evaluate(row["method"],candidate,output/"confirmations"/row["method"],output)
            assert read_scores(ROOT/row["scores"])==read_scores(ROOT/repeated["scores"])
            assert json.loads((ROOT/row["routes"]).read_text())==json.loads((ROOT/repeated["routes"]).read_text())
            confirmed[key]=repeated
        return confirmed[key]
    for name,candidate in arms:
        folder=output/name;folder.mkdir(exist_ok=True)
        print("Collecting native current-physics examples:",name,flush=True)
        collection_folder=(args.control_observations.resolve() if name=="original_masks" and args.control_observations else folder/"collection")
        rows,data=collect(candidate,collection_folder,meta if name=="original_masks" else None)
        initial=result_from_collection(name+"_unadapted",candidate,collection_folder,rows)
        results.append(initial);save_json(output/"results_so_far.json",results)
        print(f"{name} before adaptation: {initial['fitness']:.9f} | {initial['collected']}/30",flush=True)
        if qualifies(initial):confirm(initial);goal=True;break
        model=(pilot.Student(Rover(candidate.copy()).Control,"learn_conv2") if args.learn_conv2 else
               base.Student(Rover(candidate.copy()).Control,True))
        training_audit(candidate,data,model,folder)
        optimizer=torch.optim.Adam(model.trainable(),lr=.0001)
        history=[]
        for update,design in enumerate(schedule,1):
            batch=batch_at(data,design,images=args.learn_conv2)
            raw=predictions(model,batch);loss=((raw-batch[3]).square()*batch[4]).sum()
            optimizer.zero_grad();loss.backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.trainable())
            torch.nn.utils.clip_grad_norm_(model.trainable(),1.,error_if_nonfinite=True);optimizer.step()
            with torch.no_grad():
                for p in model.trainable():p.clamp_(-100,100)
            history.append({"update":update,"window_raw_mse":float(loss.detach())})
            if update%25==0:print(f"{name} update {update} | MSE {float(loss.detach()):.6f}",flush=True)
            if update in args.checkpoints:
                exporter=pilot.export if args.learn_conv2 else base.export
                exported,changes=exporter(candidate,model)
                restored=(pilot.Student(Rover(exported.copy()).Control,"learn_conv2") if args.learn_conv2 else
                          base.Student(Rover(exported.copy()).Control,True))
                with torch.no_grad():assert torch.equal(predictions(model,batch),predictions(restored,batch))
                checkpoint=folder/f"update_{update}";checkpoint.mkdir(exist_ok=True)
                torch.save({"model":model.state_dict(),"optimizer":optimizer.state_dict(),"update":update},checkpoint/"training_state.pt")
                save_json(checkpoint/"fit.json",{"changed_parameters":changes,"exported_predictions_exact":True})
                row=pilot.evaluate(f"{name}_{update}",exported,checkpoint,output)
                results.append(row);save_json(output/"results_so_far.json",results)
                if qualifies(row):confirm(row);goal=True;break
        save_json(folder/"training_history.json",history)
        if goal:break
    winner=max(results,key=lambda r:(r["collected"],-r["fitness"]))
    fitness_winner=min(results,key=lambda r:r["fitness"])
    for row in (winner,fitness_winner):
        if row["method"]!="protected_reference":confirm(row)
    protected={}
    BASELINES.mkdir(parents=True,exist_ok=True)
    for role,row in (("collection",winner),("fitness",fitness_winner)):
        if row["method"]=="protected_reference":protected[role]=settings["source"];continue
        saved=BASELINES/(f"best_joint_{row['collected']}_{row['fitness']:.6f}".replace(".","_")+".npy")
        payload=(ROOT/row["candidate"]).read_bytes()
        if saved.exists():assert saved.read_bytes()==payload
        else:saved.write_bytes(payload)
        new_meta={"role":"Verified joint mask/steering checkpoint","roles":[r for r,x in (("collection",winner),("fitness",fitness_winner)) if x["candidate_fingerprint"]==row["candidate_fingerprint"]],
                  "source":row["candidate"],"scores":row["scores"],"routes":row["routes"],
                  "candidate_fingerprint":row["candidate_fingerprint"],"file_sha256":digest(saved),"mean_scenario_fitness":row["fitness"],
                  "collected":row["collected"],"confirmation":confirmed[row["candidate_fingerprint"]]["routes"],"confirmation_passed":True,
                  "torch_version":str(torch.__version__),"numpy_version":np.__version__,"known_scenarios_only":True}
        save_json(saved.with_suffix(".json"),new_meta);protected[role]=saved.relative_to(ROOT).as_posix()
    public_score=None
    if goal:
        native_candidate=np.load(ROOT/winner["candidate"],allow_pickle=False)
        public_score=float(udp.fitness(native_candidate)[0])
        assert abs(public_score-winner["fitness"])<2e-5 and public_score<=target["maximum_mean_fitness"]
    assert digest(source_path)==meta["file_sha256"]
    summary={"complete":True,"target_met":goal,"target":target,"results":results,"collection_winner":winner,
             "fitness_winner":fitness_winner,"protected":protected,"confirmations":confirmed,"public_fitness_if_target_met":public_score,
             "minutes_this_invocation":(perf_counter()-started)/60,
             "note":"Current-physics native journeys labelled without overrides; matched case/window schedule and training budget. "
                    "Masks differ between arms, steering/state/memory adapt. All native exports evaluated on all 30 known cases. Original reference preserved."}
    save_json(output/"summary.json",summary)
    print(json.dumps({"target_met":goal,"collection_winner":winner,"fitness_winner":fitness_winner,"protected":protected},indent=2),flush=True)
    if sys.platform=="win32":
        import winsound
        winsound.MessageBeep()


if __name__=="__main__":main()
