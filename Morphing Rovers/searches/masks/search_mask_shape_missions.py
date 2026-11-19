"""Bounded native-mission pilot in eight terrain-derived mask-shape directions.

Two coordinates per mask: toward mean selected terrain, and along a principal
terrain variation. Recorded patches construct the basis; complete native journey
fitness selects candidates. Eight initial designs and two score-guided follow-ups
are evaluated, with an independent repeat if a selected improvement is found.
Use --terrain-set all to include easy, moderate and difficult recorded patches;
the default hard setting preserves the original difficult-terrain experiment.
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

SEARCHES = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SEARCHES), str(SEARCHES / "predictive"), str(Path(__file__).resolve().parent)]
from _paths import BASELINES, MASK_RESULTS, ROOT
from compare_all_mask_blends import fingerprint, read_scores
import compare_convolutions_and_morph_requests as pilot
from refine_native_journey_masks import load_recordings
from test_merged_sigmoid_scales import verify_routes
from morphing_udp import Rover, udp

SOURCE = BASELINES / "best_conv2_kaggle_2_300927.npy"
RECORDING = MASK_RESULTS / "native_journey_masks_20261117_152905_198543Z"
RADIUS = .20  # One unit of a coordinate has 20% of its source mask's L2 norm.


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def candidate_at(source, directions, coordinates):
    coordinates = np.asarray(coordinates, dtype=float)
    assert coordinates.shape == (8,) and np.isfinite(coordinates).all()
    assert np.max(abs(coordinates)) <= 1
    candidate = source.copy()
    candidate[:484] = (source[:484] + coordinates @ directions).astype(np.float32)
    assert np.array_equal(candidate[484:], source[484:]), "NN or activation changed"
    assert np.array_equal(candidate[[60,181,302,423]], source[[60,181,302,423]])
    lower, upper = map(np.asarray, udp.get_bounds())
    assert np.isfinite(candidate).all() and np.all(candidate >= lower) and np.all(candidate <= upper)
    assert np.array_equal(candidate, np.asarray(Rover(candidate.copy()).chromosome))
    return candidate


def build_basis(source, patches, factors, groups, terrain_set="hard"):
    assert terrain_set in ("hard", "all")
    flat = patches.reshape(-1,121).astype(float)
    norms = np.linalg.norm(flat,axis=1)
    assert np.all(norms > 0)
    masks = source[:484].reshape(4,121)
    owner = factors.argmax(axis=1)
    hard = factors.max(axis=1) < .5
    directions = np.zeros((8,484),dtype=float)
    details = []
    for mode, mask in enumerate(masks):
        selected = (owner == mode) & (hard if terrain_set == "hard" else np.ones(len(owner), dtype=bool))
        assert selected.sum() >= 20, (mode, int(selected.sum()))
        ids = groups[selected]
        counts = np.bincount(ids,minlength=30)
        # Equal total weight per represented case; long routes do not dominate.
        weights = 1./counts[ids]
        weights /= weights.sum()
        mask_norm = float(np.linalg.norm(mask))
        targets = flat[selected] * (mask_norm/norms[selected,None])
        # The official centre parameters remain exactly unchanged.
        targets[:,60] = mask[60]
        mean = np.sum(targets*weights[:,None],axis=0)
        toward = mean-mask
        toward[60] = 0
        assert np.linalg.norm(toward) > 1e-8
        axis_a = toward/np.linalg.norm(toward)
        centered = targets-mean
        centered[:,60] = 0
        # Isolate another terrain feature, not another copy of the first knob.
        centered -= np.outer(centered @ axis_a, axis_a)
        covariance = centered.T @ (weights[:,None]*centered)
        eigenvalues,eigenvectors = np.linalg.eigh(covariance)
        axis_b = eigenvectors[:,-1]
        axis_b[60] = 0
        axis_b -= (axis_b @ axis_a)*axis_a
        axis_b /= np.linalg.norm(axis_b)
        # Remove arbitrary eigensolver sign for reproducible basis metadata.
        if axis_b[np.argmax(abs(axis_b))] < 0:
            axis_b *= -1
        assert abs(axis_a @ axis_b) < 1e-10
        for offset, axis in enumerate((axis_a,axis_b)):
            directions[2*mode+offset,mode*121:(mode+1)*121] = RADIUS*mask_norm*axis
        details.append({"mask_index":mode,"selected_owned_patches":int(selected.sum()),
                        "hard_owned_patches":int(np.count_nonzero(selected & hard)),
                        "other_owned_patches":int(np.count_nonzero(selected & ~hard)),
                        "represented_cases":int(np.count_nonzero(counts)),
                        "source_mask_norm":mask_norm,"direction_norm":RADIUS*mask_norm,
                        "variation_eigenvalue":float(eigenvalues[-1]),
                        "weighted_distance_to_mean":float(np.linalg.norm(toward)),
                        "direction_dot":float(axis_a @ axis_b)})
    radius = abs(directions).sum(axis=0)
    lower, upper = map(np.asarray,udp.get_bounds())
    assert np.all(source[:484]-radius >= lower[:484]) and np.all(source[:484]+radius <= upper[:484])
    assert np.array_equal(candidate_at(source,directions,np.zeros(8)),source)
    return directions, details


def plot_basis(source, directions, output, terrain_set="hard"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(4,3,figsize=(11,11),layout="constrained")
    for mode in range(4):
        mask=source[mode*121:(mode+1)*121].reshape(11,11)
        im=axes[mode,0].imshow(mask,cmap="terrain")
        axes[mode,0].set_title(f"Current mask {mode}")
        fig.colorbar(im,ax=axes[mode,0],shrink=.7)
        mean_label = "A: toward all-terrain mean" if terrain_set == "all" else "A: toward difficult-terrain mean"
        for column,label in ((1,mean_label),(2,"B: terrain variation")):
            delta=directions[2*mode+column-1,mode*121:(mode+1)*121].reshape(11,11)
            limit=float(abs(delta).max())
            im=axes[mode,column].imshow(delta,cmap="RdBu_r",vmin=-limit,vmax=limit)
            axes[mode,column].set_title(label,fontsize=10)
            fig.colorbar(im,ax=axes[mode,column],shrink=.7)
        for ax in axes[mode]:
            ax.set(xticks=[],yticks=[])
    fig.suptitle(f"Eight shape coordinates from {'all recorded' if terrain_set == 'all' else 'difficult'} terrain; centre cells fixed\nA +1 coordinate adds the displayed change; -1 subtracts it")
    fig.savefig(output/"mask_shape_directions.png",dpi=140)
    plt.close(fig)


def initial_designs():
    # Four interpretable one-mask probes, followed by two opposing mixed pairs.
    designs=[]
    for mode in range(4):
        point=np.zeros(8)
        point[2*mode]=.5
        designs.append((f"mean_mask_{mode}",point))
    a=np.array([1,1,-1,-1,1,-1,-1,1])*.35
    b=np.array([1,-1,1,-1,-1,1,-1,1])*.35
    designs += [("mixed_a",a),("mixed_a_opposite",-a),("mixed_b",b),("mixed_b_opposite",-b)]
    return designs


def plot_results(rows, baseline, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(11,6),layout="constrained")
    labels=["Current rover"]+[r["method"] for r in rows]
    scores=[baseline]+[r["fitness"] for r in rows]
    counts=[28]+[r["collected"] for r in rows]
    for i,(label,score,count) in enumerate(zip(labels,scores,counts)):
        ax.scatter(score,i,color="#1b9e77" if i==0 else "#2166ac",s=45)
        ax.annotate(f" {score:.6f} | {count}/30",(score,i),xytext=(5,0),textcoords="offset points",va="center",fontsize=9)
    ax.axvline(baseline,color="#1b9e77",linestyle="--",linewidth=1)
    ax.set(yticks=range(len(labels)),yticklabels=labels,xlabel="Mean native mission fitness (lower is better)",
           title="Terrain-derived mask shapes selected by complete journeys")
    ax.invert_yaxis()
    low,high=min(scores),max(scores)
    ax.set_xlim(low-.05*max(high-low,.01),high+.25*max(high-low,.01))
    fig.savefig(output/"mask_shape_missions.png",dpi=150)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--resume",type=Path)
    parser.add_argument("--prepare-only",action="store_true",help="Build and inspect the basis, run no journeys")
    parser.add_argument("--terrain-set",choices=("hard", "all"),default="hard",
                        help="Terrain used to construct shape directions; mission evaluation always uses all 30 cases")
    args=parser.parse_args()
    if args.output and args.resume:
        parser.error("Use --output or --resume")
    started=perf_counter()
    torch.set_num_threads(1)
    source=np.load(SOURCE,allow_pickle=False)
    metadata=json.loads(SOURCE.with_suffix(".json").read_text())
    assert fingerprint(source)==metadata["candidate_fingerprint"] and digest(SOURCE)==metadata["file_sha256"]
    assert metadata["torch_version"]==str(torch.__version__) and metadata["numpy_version"]==np.__version__
    recording=json.loads((RECORDING/"settings.json").read_text())
    assert recording["fingerprint"]==fingerprint(source)
    for key in ("torch_version","numpy_version"):
        assert recording[key]==metadata[key]
    assert recording["source_hashes"]["morphing_udp.py"]==digest(ROOT/"morphing_udp.py")
    reference_rows=read_scores(ROOT/metadata["scores"])
    assert reference_rows==read_scores(RECORDING/"baseline/network.csv")
    verify_routes(reference_rows,ROOT/metadata["routes"])
    assert json.loads((ROOT/metadata["routes"]).read_text())==json.loads((RECORDING/"baseline/network_routes.json").read_text())
    baseline=float(np.mean([r["fitness"] for r in reference_rows]))
    inputs=[*sorted((RECORDING/"baseline").glob("patches_*.npz")),SOURCE,SOURCE.with_suffix(".json"),
            ROOT/metadata["scores"],ROOT/metadata["routes"],Path(__file__),ROOT/"morphing_udp.py",
            Path(pilot.__file__),SEARCHES/"masks/compare_all_mask_blends.py",SEARCHES/"masks/refine_native_journey_masks.py"]
    assert len(list((RECORDING/"baseline").glob("patches_*.npz")))==30
    settings={"source":SOURCE.relative_to(ROOT).as_posix(),"source_fingerprint":fingerprint(source),
              "recording":RECORDING.relative_to(ROOT).as_posix(),"torch_version":str(torch.__version__),
              "numpy_version":np.__version__,"radius":RADIUS,"terrain_set":args.terrain_set,
              "initial_candidates":8,"adaptive_candidates":2,
              "source_hashes":{p.relative_to(ROOT).as_posix():digest(p) for p in inputs},
              "native_network_only":True,"teacher_targets":False,"training":False,
              "selection":"Full mean mission fitness; selected winner must retain every baseline collection"}
    output=args.resume or args.output or MASK_RESULTS/(f"mask_shape_missions_{args.terrain_set}_"+datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%fZ"))
    output=output.resolve()
    if args.resume:
        assert json.loads((output/"settings.json").read_text())==settings,"Run provenance changed"
    else:
        output.mkdir(parents=True,exist_ok=False)
        save_json(output/"settings.json",settings)
        (output/"runner_snapshot.py").write_bytes(Path(__file__).read_bytes())
    print("Results:",output,flush=True)
    patches,factors,active,groups=load_recordings(RECORDING/"baseline")
    directions,details=build_basis(source,patches,factors,groups,args.terrain_set)
    if (output/"directions.npy").exists():
        assert np.array_equal(np.load(output/"directions.npy",allow_pickle=False),directions)
    else:
        np.save(output/"directions.npy",directions)
    save_json(output/"basis.json",{"directions":details,"patches":len(patches),
              "terrain_set":args.terrain_set,
              "coordinates":"Two per mask: toward mean normalized selected terrain; orthogonal principal variation",
              "patch_selection":"All recorded patches" if args.terrain_set == "all" else "Best existing speed factor below 0.5",
              "assignment":"Each patch belongs to its best existing mask",
              "weights":"Equal weight per represented known case within each mask",
              "not_a_fitness_estimate":True})
    plot_basis(source,directions,output,args.terrain_set)
    designs=initial_designs()
    for _,point in designs:
        candidate_at(source,directions,point)
    for point in np.r_[np.eye(8),-np.eye(8)]:
        candidate_at(source,directions,point)
    print("Setup OK: 8 shape coordinates, zero preserves source, full search box in bounds; NN and centres fixed.",flush=True)
    print(f"Terrain set: {args.terrain_set} | selected patch counts:",[r["selected_owned_patches"] for r in details],flush=True)
    assert sum(r["selected_owned_patches"] for r in details) == (len(patches) if args.terrain_set == "all" else int(np.count_nonzero(factors.max(axis=1) < .5)))
    if args.prepare_only:
        return
    results=[]
    evaluated={fingerprint(source):{"method":"baseline","fitness":baseline,"collected":28,"coordinates":[0.]*8}}
    def evaluate(name,point):
        candidate=candidate_at(source,directions,point)
        key=fingerprint(candidate)
        if key in evaluated:
            return evaluated[key]
        result=pilot.evaluate(name,candidate,output/name,output)
        rows=read_scores(output/name/"network.csv")
        result.update(coordinates=np.asarray(point).tolist(),
                      lost_collections=[f"M{a['map']} S{a['scenario']}" for a,b in zip(reference_rows,rows) if a["collected"] and not b["collected"]],
                      gained_collections=[f"M{a['map']} S{a['scenario']}" for a,b in zip(reference_rows,rows) if not a["collected"] and b["collected"]])
        save_json(output/name/"result.json",result)
        evaluated[key]=result
        results.append(result)
        save_json(output/"trials.json",results)
        return result
    for name,point in designs:
        evaluate(name,point)
    # Use actual mission outcomes, not terrain matching, to choose the next direction.
    retaining=[r for r in results if not r["lost_collections"]]
    anchor=min(retaining or results,key=lambda r:r["fitness"])
    anchor_point=np.asarray(anchor["coordinates"])
    save_json(output/"adaptive_plan.json",{"anchor":anchor["method"],"anchor_fitness":anchor["fitness"],
              "rule":"Choose best initial feasible mission result (or best score if none retain collections); test half and 1.5 times its coordinates",
              "candidates":[{"name":name,"coordinates":(scale*anchor_point).tolist()} for name,scale in (("adaptive_half",.5),("adaptive_farther",1.5))]})
    for name,scale in (("adaptive_half",.5),("adaptive_farther",1.5)):
        evaluate(name,scale*anchor_point)
    improving=[r for r in results if not r["lost_collections"] and r["fitness"] < baseline]
    winner=min(improving,key=lambda r:r["fitness"]) if improving else None
    confirmation=None
    if winner:
        candidate=np.load(ROOT/winner["candidate"],allow_pickle=False)
        confirmation=pilot.evaluate("independent_repeat",candidate,output/"confirmation",output)
        assert read_scores(ROOT/winner["scores"])==read_scores(output/"confirmation/network.csv")
        assert json.loads((ROOT/winner["routes"]).read_text())==json.loads((output/"confirmation/network_routes.json").read_text())
    best_candidate=source if winner is None else np.load(ROOT/winner["candidate"],allow_pickle=False)
    np.save(output/"best_candidate.npy",best_candidate)
    assert digest(SOURCE)==metadata["file_sha256"]
    summary={"complete":True,"baseline_fitness":baseline,"baseline_collected":28,"trials":results,
             "winner":"baseline" if winner is None else winner["method"],
             "best_fitness":baseline if winner is None else winner["fitness"],
             "best_collected":28 if winner is None else winner["collected"],
             "best_fingerprint":fingerprint(best_candidate),"confirmation":confirmation,
             "fresh_journeys":30*len(results)+(30 if winner else 0),"baseline_reused":True,
             "minutes_this_invocation":(perf_counter()-started)/60,
             "note":"Eight terrain-derived shape variables; complete native mission scores guide selection and two adaptive probes. "
                    "Known-case optimization, not unseen validation. No NN learning or steering override. Original protected files unchanged."}
    save_json(output/"summary.json",summary)
    plot_results(results,baseline,output)
    print(f"Pilot finished | winner {summary['winner']} | {summary['best_fitness']:.9f} | {summary['best_collected']}/30",flush=True)
    if sys.platform=="win32":
        import winsound
        winsound.MessageBeep()


if __name__=="__main__":
    main()
