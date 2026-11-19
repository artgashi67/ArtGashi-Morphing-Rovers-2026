"""Prepare mask candidates for controller adaptation, using all native terrain.

The patch objective is only a proposal generator. Native and teacher journeys
remain separate; a teacher success is not a saved-network success. Old masks,
NN parameters and protected candidates are retained for matched comparisons.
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

SEARCHES=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(SEARCHES),str(SEARCHES/"masks"),str(Path(__file__).resolve().parent)]
from _paths import ROOT,BASELINES,PREDICTIVE_RESULTS
from compare_all_mask_blends import fingerprint,read_scores,run_checkpointed
from refine_native_journey_masks import load_recordings
from test_merged_sigmoid_scales import verify_routes
from terrain_lookahead_teacher import run_terrain_teacher_scenario
from morphing_udp import Rover,udp,velocity_function,EPS_C,SCENARIO_POSITIONS,MAX_DV,SIM_TIME_STEPS,SAMPLE_RADIUS

SOURCE=BASELINES/"best_conv2_kaggle_2_300927.npy"
RECORDING=ROOT/"results/masks/native_journey_masks_20261117_152905_198543Z"
CENTRES=np.array([60,181,302,423])


def save_json(path,value):
    path.write_text(json.dumps(value,indent=2)+"\n",encoding="utf-8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def speed_matrix(masks,patches):
    """Differentiable batch form of the official four-mask speed calculation."""
    masks=masks.reshape(4,121)
    norms=masks.norm(dim=1).clamp_min(1e-12)
    pn=patches.norm(dim=1).clamp_min(1e-12)
    cosine=(patches @ masks.T)/(pn[:,None]*norms[None,:])
    distance=(2-2*cosine.clamp(-1,1)).clamp_min(1e-12).sqrt()
    shape=1-.5*distance
    luminance=(2*pn[:,None]*norms[None,:]+EPS_C)/(pn[:,None].square()+norms[None,:].square()+EPS_C)
    mismatch=2*(1-shape*luminance.sqrt())
    return 1/(1+mismatch.pow(3))


def make_candidate(source,masks):
    result=source.copy()
    result[:484]=masks.detach().reshape(-1).float().numpy()
    lower,upper=map(np.asarray,udp.get_bounds())
    assert np.array_equal(result[484:],source[484:])
    assert np.isfinite(result).all() and np.all(result>=lower) and np.all(result<=upper)
    assert np.all(result[CENTRES]>0)
    assert np.array_equal(result,np.asarray(Rover(result.copy()).chromosome))
    return result


def teacher_case(rover,m,s,record,unused):
    return run_terrain_teacher_scenario(rover,m,s,record,4)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--resume",type=Path)
    parser.add_argument("--updates",type=int,nargs="+",default=[100,300])
    parser.add_argument("--missed-case-weight",type=float,default=2.)
    parser.add_argument("--deadline-penalty",type=float,default=0.,help="Penalty for insufficient predicted active speed on recorded routes")
    args=parser.parse_args()
    if args.output and args.resume:parser.error("Use --output or --resume")
    assert args.updates==sorted(set(args.updates)) and min(args.updates)>0
    assert np.isfinite(args.missed_case_weight) and args.missed_case_weight>=1
    assert np.isfinite(args.deadline_penalty) and args.deadline_penalty>=0
    started=perf_counter();torch.set_num_threads(1)
    source=np.load(SOURCE,allow_pickle=False)
    meta=json.loads(SOURCE.with_suffix(".json").read_text())
    assert digest(SOURCE)==meta["file_sha256"] and fingerprint(source)==meta["candidate_fingerprint"]
    assert meta["torch_version"]==str(torch.__version__) and meta["numpy_version"]==np.__version__
    recorded=json.loads((RECORDING/"settings.json").read_text())
    assert recorded["fingerprint"]==fingerprint(source)
    assert recorded["source_hashes"]["morphing_udp.py"]==digest(ROOT/"morphing_udp.py")
    rows=read_scores(ROOT/meta["scores"])
    assert rows==read_scores(RECORDING/"baseline/network.csv")
    verify_routes(rows,ROOT/meta["routes"])
    settings={"source":SOURCE.relative_to(ROOT).as_posix(),"source_fingerprint":fingerprint(source),
              "source_sha256":digest(SOURCE),"torch_version":str(torch.__version__),"numpy_version":np.__version__,
              "checkpoints":args.updates,"learning_rate":.03,"missed_case_weight":args.missed_case_weight,
              "objective":"0.7 best available + 0.3 original active speed; penalize loss of useful matches",
              "protection_weight":5.,"anchor_weight":.001,"centres":"Learnable, positive; original NN unchanged",
              "deadline_penalty":args.deadline_penalty,
              "source_hashes":{p.relative_to(ROOT).as_posix():digest(p) for p in (
                  Path(__file__),ROOT/"morphing_udp.py",Path(sys.modules[teacher_case.__module__].__file__),
                  SEARCHES/"predictive/terrain_lookahead_teacher.py",SEARCHES/"masks/compare_all_mask_blends.py",
                  *sorted((RECORDING/"baseline").glob("patches_*.npz")))}}
    output=(args.resume or args.output or PREDICTIVE_RESULTS/("joint_masks_"+datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%fZ"))).resolve()
    if args.resume:assert json.loads((output/"settings.json").read_text())==settings
    else:
        output.mkdir(parents=True,exist_ok=False);save_json(output/"settings.json",settings)
        (output/"runner_snapshot.py").write_bytes(Path(__file__).read_bytes())
    print("Results:",output,flush=True)
    patches,factors,active,groups=load_recordings(RECORDING/"baseline")
    flat=torch.tensor(patches.reshape(-1,121),dtype=torch.float64)
    original=torch.tensor(source[:484].reshape(4,121),dtype=torch.float64)
    masks=torch.nn.Parameter(original.clone())
    group_tensor=torch.from_numpy(groups)
    active_tensor=torch.from_numpy(active)
    baseline=torch.tensor(factors,dtype=torch.float64)
    with torch.no_grad():
        error=float((speed_matrix(masks,flat)-baseline).abs().max())
    assert error<2e-6,error
    counts=np.bincount(groups,minlength=30)
    importance=np.array([1. if r["collected"] else args.missed_case_weight for r in rows])
    weights=torch.tensor(importance[groups]/counts[groups]/importance.sum(),dtype=torch.float64)
    assert abs(float(weights.sum())-1)<1e-12
    old_best=baseline.max(dim=1).values
    routes=json.loads((ROOT/meta["routes"]).read_text())
    deadline_targets=[]
    for case in range(30):
        m,s=divmod(case,5)
        positions=np.column_stack([routes[m][s]["x"],routes[m][s]["y"]])
        target=SCENARIO_POSITIONS[m][s][2:4].numpy()
        distances=np.linalg.norm(positions-target,axis=1)
        travelled=np.linalg.norm(np.diff(positions,axis=0),axis=1).sum()
        efficiency=max(.1,float((distances[0]-distances[-1])/travelled))
        required=float((distances[0]-SAMPLE_RADIUS)/(SIM_TIME_STEPS*MAX_DV*efficiency))
        assert 0<required<1,(m,s,required)
        deadline_targets.append({"map":m+1,"scenario":s+1,"recorded_progress_efficiency":efficiency,"required_mean_speed":required})
    required=torch.tensor([r["required_mean_speed"] for r in deadline_targets],dtype=torch.float64)
    count_tensor=torch.tensor(counts,dtype=torch.float64)
    save_json(output/"deadline_targets.json",deadline_targets)
    index=torch.arange(len(flat))
    optimizer=torch.optim.Adam([masks],lr=.03)
    history=[];snapshots=[]
    for update in range(max(args.updates)+1):
        speeds=speed_matrix(masks,flat)
        best=speeds.max(dim=1).values
        used=speeds[index,active_tensor]
        case_active=torch.zeros(30,dtype=torch.float64).scatter_add(0,group_tensor,used)/count_tensor
        deadline_loss=(required-case_active).relu().square().mean()
        reward=(weights*(.7*best+.3*used)).sum()
        damage=(old_best-best-.01).relu().square()
        anchor=((masks-original).square().sum(1)/original.square().sum(1)).mean()
        loss=-reward+5*(weights*damage).sum()+.001*anchor+args.deadline_penalty*deadline_loss
        if update%25==0 or update in args.updates:
            case_best=[float(best[group_tensor==case].detach().mean()) for case in range(30)]
            history.append({"update":update,"loss":float(loss.detach()),"mean_case_best_speed":float(np.mean(case_best)),
                            "failed_case_best_speed":[case_best[i] for i,r in enumerate(rows) if not r["collected"]],
                            "failed_case_active_speed":[float(case_active[i].detach()) for i,r in enumerate(rows) if not r["collected"]],
                            "deadline_shortfall_cases":int((case_active.detach()<required).sum()),
                            "maximum_cell_change":float((masks-original).detach().abs().max())})
            print(f"Masks update {update} | best speed {history[-1]['mean_case_best_speed']:.4f} | "
                  f"missed cases {history[-1]['failed_case_best_speed']}",flush=True)
        if update in args.updates:
            candidate=make_candidate(source,masks)
            folder=output/f"masks_{update}";folder.mkdir(exist_ok=True)
            path=folder/"candidate.npy"
            if path.exists():assert np.array_equal(np.load(path,allow_pickle=False),candidate)
            else:np.save(path,candidate)
            # Verify exported float32 masks with the simulator, not just training arithmetic.
            restored=Rover(candidate.copy())
            with torch.no_grad():
                actual=np.array([[float(velocity_function(mask,torch.from_numpy(patches[i]))) for mask in restored.form_masks]
                                 for i in range(0,len(patches),max(1,len(patches)//100))])
                fast=speed_matrix(torch.tensor(candidate[:484].reshape(4,121),dtype=torch.float64),
                                  flat[::max(1,len(patches)//100)]).numpy()
            assert np.max(abs(actual-fast))<2e-6
            snapshots.append({"update":update,"candidate":path.relative_to(ROOT).as_posix(),
                              "fingerprint":fingerprint(candidate),"fit":history[-1]})
            torch.save({"masks":masks.detach(),"optimizer":optimizer.state_dict(),"update":update},folder/"mask_optimizer.pt")
        if update==max(args.updates):break
        optimizer.zero_grad();loss.backward()
        assert masks.grad is not None and torch.isfinite(masks.grad).all()
        torch.nn.utils.clip_grad_norm_([masks],1.,error_if_nonfinite=True);optimizer.step()
        with torch.no_grad():
            masks.clamp_(-100,100)
            masks[:,60].clamp_(min=1e-6)
    save_json(output/"mask_fit_history.json",history)
    save_json(output/"mask_proposals.json",snapshots)
    # First check the actual teacher on the two long failures, respecting cooldown and maps.
    failed=[(r["map"]-1,r["scenario"]-1) for r in rows if not r["collected"]]
    feasibility=[]
    for snapshot in snapshots:
        folder=ROOT/snapshot["candidate"];candidate=np.load(folder,allow_pickle=False)
        check_folder=folder.parent/"teacher_failed_cases";check_folder.mkdir(exist_ok=True)
        result=run_checkpointed(candidate,check_folder,failed,scenario_runner=teacher_case,result_prefix="teacher")
        entry={"update":snapshot["update"],"rows":result,"collected":sum(r["collected"] for r in result)}
        feasibility.append(entry)
        print("Teacher feasibility:",json.dumps(entry),flush=True)
    save_json(output/"mask_stage_summary.json",{"complete":True,"proposals":snapshots,"teacher_failed_cases":feasibility,
              "initial_formula_error":error,"minutes":(perf_counter()-started)/60,
              "note":"Mask fitting uses all recorded terrain; teacher probes are diagnostics, not native-NN results. "
                     "Steering adaptation is the next stage. Original protected source unchanged."})
    assert digest(SOURCE)==meta["file_sha256"]


if __name__=="__main__":main()
