"""Search individual mask cells while protecting useful recorded terrain.

Each of four searches starts independently from the original teacher masks.
Scenarios 1-3 on each map guide coordinate search; 4-5 screen its final proposal.
These are known challenge recordings, not unseen validation maps. A patch score
does not replace full mission fitness. No neural parameters are optimized.
"""

import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

SEARCHES = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SEARCHES), str(SEARCHES / "diagnostics")]
from _paths import MASK_RESULTS
from compare_all_mask_blends import fingerprint, historical_runs, read_scores, run_checkpointed
from compare_waypoint_teachers import cached_reference
from morphing_udp import EPS_C, MASK_SIZE, Rover, udp, velocity_function

RECORDING = MASK_RESULTS / "lookahead_masks_20261105_170833_781606Z"
REFERENCE = MASK_RESULTS / "mask2_lookahead_updates_20261105_171752_582126Z"
STEPS = (0.02, 0.005)
LIMITS = {"max_cell_change": .1, "max_protected_patch_loss": .02,
          "max_protected_case_mean_loss": .002, "max_case_coverage_mean_loss": .001}


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def speeds_from_products(norm_squared, products, patch_norms):
    """The simulator's speed formula, computed for many fixed patches at once."""
    norm = np.sqrt(norm_squared)
    cosine = np.clip(products / (norm*patch_norms), -1., 1.)
    unit_distance = np.sqrt(np.maximum(0., 2.-2.*cosine))
    shape_match = 1.-.5*unit_distance
    luminance = (2.*norm*patch_norms+EPS_C)/(norm_squared+patch_norms**2+EPS_C)
    mismatch = 2.*(1.-shape_match*np.sqrt(luminance))
    return 1./(1.+mismatch**3)


def case_means(values, subset, groups):
    counts = np.bincount(groups[subset], minlength=30)
    totals = np.bincount(groups[subset], weights=values[subset], minlength=30)
    return totals[counts > 0]/counts[counts > 0]


def average(values, subset, groups):
    means = case_means(values, subset, groups)
    return float(means.mean()) if len(means) else 0.


def assess(speeds, mode, factors, active, groups, subset):
    original_speed = factors[:,mode]
    other = np.delete(factors, mode, axis=1).max(axis=1)
    old_best = factors.max(axis=1)
    coverage_delta = np.maximum(other, speeds)-old_best
    # Preserve both actual movement uses and unique best-mask matches.
    protected = subset & ((active == mode) | (original_speed > other+1e-7))
    hard = subset & (old_best < .5)
    speed_delta = speeds-original_speed
    loss = np.maximum(-speed_delta, 0.)
    coverage_gain = average(coverage_delta, subset, groups)
    hard_gain = average(coverage_delta, hard, groups)
    protected_loss = average(loss, protected, groups)
    worst_patch_loss = float(loss[protected].max()) if protected.any() else 0.
    protected_case = case_means(speed_delta, protected, groups)
    worst_case_loss = max(0., -float(protected_case.min())) if len(protected_case) else 0.
    worst_coverage_loss = max(0., -float(case_means(coverage_delta, subset, groups).min()))
    feasible = (worst_patch_loss <= LIMITS["max_protected_patch_loss"]+1e-7
                and worst_case_loss <= LIMITS["max_protected_case_mean_loss"]+1e-7
                and worst_coverage_loss <= LIMITS["max_case_coverage_mean_loss"]+1e-7)
    return {"objective": coverage_gain+.5*hard_gain-2.*protected_loss,
            "coverage_gain": coverage_gain, "hard_coverage_gain": hard_gain,
            "protected_mean_loss": protected_loss, "worst_protected_patch_loss": worst_patch_loss,
            "worst_protected_case_mean_loss": worst_case_loss,
            "worst_case_coverage_mean_loss": worst_coverage_loss, "passes_guards": bool(feasible)}


def search_one(mask, mode, patches, factors, active, groups, train, rng):
    original = mask.ravel().astype(float)
    current = original.copy()
    products = patches @ current
    norms = np.linalg.norm(patches, axis=1)
    norm_squared = float(current @ current)
    best = assess(speeds_from_products(norm_squared, products, norms), mode, factors, active, groups, train)
    history, accepted = [], 0
    coordinates = np.delete(np.arange(MASK_SIZE**2), MASK_SIZE**2//2)
    for step in STEPS:
        for coordinate in rng.permutation(coordinates):
            choices = []
            for sign in (-1,1):
                value = float(np.float32(current[coordinate]+sign*step))
                change = value-current[coordinate]
                if abs(value-original[coordinate]) > LIMITS["max_cell_change"] or not -100 <= value <= 100:
                    continue
                proposed_products = products+change*patches[:,coordinate]
                proposed_norm = norm_squared+2.*current[coordinate]*change+change**2
                speeds = speeds_from_products(proposed_norm, proposed_products, norms)
                metrics = assess(speeds, mode, factors, active, groups, train)
                choices.append((metrics, change, proposed_products, proposed_norm))
                history.append({"trial": len(history)+1, "mask_index": mode, "coordinate": int(coordinate),
                                "row": int(coordinate//MASK_SIZE), "column": int(coordinate%MASK_SIZE),
                                "signed_step": float(change), **metrics, "accepted": False})
            feasible = [c for c in choices if c[0]["passes_guards"] and c[0]["objective"] > best["objective"]+1e-7]
            if feasible:
                metrics, change, products, norm_squared = max(feasible, key=lambda c:c[0]["objective"])
                current[coordinate] += change
                best = metrics
                accepted += 1
                selected_row = next(r for r in reversed(history[-len(choices):]) if r["signed_step"] == change)
                selected_row["accepted"] = True
        print(f"Mask {mode} | cell step {step:g} | accepted {accepted} | train objective {best['objective']:+.8f}", flush=True)
    return current.astype(np.float32).reshape(MASK_SIZE,MASK_SIZE), history


def plot_masks(output, original, proposals):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(4,3,figsize=(11,12),layout="constrained")
    masks = Rover(original.copy()).form_masks.numpy()
    for mode, row in enumerate(proposals):
        changed = np.load(output / row["folder"] / "candidate.npy")[mode*121:(mode+1)*121].reshape(11,11)
        low, high = float(min(masks[mode].min(),changed.min())), float(max(masks[mode].max(),changed.max()))
        for ax, values, title in [(axes[mode,0],masks[mode],f"Original mask {mode}"),
                                  (axes[mode,1],changed,f"Cell search: mask {mode}")]:
            im=ax.imshow(values,cmap="terrain",vmin=low,vmax=high)
            ax.set_title(title,fontsize=10)
            fig.colorbar(im,ax=ax,shrink=.7)
        delta=changed-masks[mode]
        limit=max(float(abs(delta).max()),1e-6)
        im=axes[mode,2].imshow(delta,cmap="RdBu_r",vmin=-limit,vmax=limit)
        axes[mode,2].set_title(f"Change | screening {'passes' if row['eligible'] else 'rejects'}",fontsize=10)
        fig.colorbar(im,ax=axes[mode,2],shrink=.7)
        for ax in axes[mode]: ax.set(xticks=[],yticks=[])
    fig.suptitle("Four independent proposals; only one mask changes in each candidate\nPatch-screen results need full mission verification")
    fig.savefig(output / "mask_cell_changes.png",dpi=140)
    plt.close(fig)


def screen(output, seed):
    original = np.load(REFERENCE / "best_teacher_candidate.npy",allow_pickle=False)
    assert np.array_equal(original,np.load(RECORDING / "source_candidate.npy",allow_pickle=False))
    with np.load(RECORDING / "terrain_patches.npz",allow_pickle=False) as saved:
        patches = saved["patches"].reshape(-1,121).astype(float)
        factors = saved["speed_factors"].astype(float)
    with (RECORDING / "steps.csv").open(newline="",encoding="utf-8") as handle:
        steps = list(csv.DictReader(handle))
    assert patches.shape == (len(steps),121) and factors.shape == (len(steps),4)
    groups = np.array([(int(r["map"])-1)*5+int(r["scenario"])-1 for r in steps])
    active = np.array([int(r["movement_mode"]) for r in steps])
    train = groups%5 < 3
    holdout = ~train
    assert len(set(groups[train]))==18 and len(set(groups[holdout]))==12
    output.mkdir(parents=True,exist_ok=False)
    np.save(output / "starting_teacher_candidate.npy",original)
    np.savez_compressed(output / "screen_split.npz",train_indices=np.flatnonzero(train),holdout_indices=np.flatnonzero(holdout))
    masks = Rover(original.copy()).form_masks.numpy()
    norm = np.linalg.norm(patches,axis=1)
    # Ground-truth comparison with the recorded simulator speeds for all patches.
    baseline_error = max(float(np.max(abs(speeds_from_products(float(m.ravel().astype(float)@m.ravel().astype(float)),
                                          patches@m.ravel().astype(float),norm)-factors[:,i]))) for i,m in enumerate(masks))
    assert baseline_error < 2e-6, baseline_error
    lower,upper=(np.asarray(b) for b in udp.get_bounds())
    proposals=[]
    for mode in range(4):
        changed,history=search_one(masks[mode],mode,patches,factors,active,groups,train,np.random.default_rng(seed+mode))
        candidate=original.copy()
        first,last=mode*121,(mode+1)*121
        candidate[first:last]=changed.ravel()
        assert np.array_equal(candidate[:first],original[:first]) and np.array_equal(candidate[last:],original[last:])
        assert candidate[first+60]==original[first+60]
        assert np.isfinite(candidate).all() and np.all(candidate>=lower) and np.all(candidate<=upper)
        assert np.array_equal(candidate,np.asarray(Rover(candidate.copy()).chromosome))
        # Recheck final proposals with the ACTUAL scalar simulator, not the fast screen.
        with torch.no_grad():
            speeds=np.array([float(velocity_function(torch.from_numpy(changed),torch.tensor(p.reshape(11,11),dtype=torch.float32))) for p in patches])
        fast=speeds_from_products(float(changed.ravel().astype(float)@changed.ravel().astype(float)),patches@changed.ravel().astype(float),norm)
        error=float(np.max(abs(speeds-fast)))
        assert error<2e-6,error
        training=assess(speeds,mode,factors,active,groups,train)
        held=assess(speeds,mode,factors,active,groups,holdout)
        eligible=training["passes_guards"] and held["passes_guards"] and min(training["objective"],held["objective"])>1e-7
        folder=output/f"mask_{mode}"
        folder.mkdir()
        np.save(folder/"candidate.npy",candidate)
        write_csv(folder/"cell_trials.csv",history)
        row={"mask_index":mode,"folder":folder.name,"candidate_fingerprint":fingerprint(candidate),
             "changed_cells":int((changed!=masks[mode]).sum()),"maximum_cell_change":float(abs(changed-masks[mode]).max()),
             "accepted_coordinate_updates":sum(r["accepted"] for r in history),"eligible":bool(eligible),
             "training":training,"held_scenarios":held,"maximum_fast_speed_error":error,
             "rank_score":min(training["objective"],held["objective"])}
        proposals.append(row)
        (folder/"screen.json").write_text(json.dumps(row,indent=2),encoding="utf-8")
        print(f"Mask {mode}: changed {row['changed_cells']} cells | train {training['objective']:+.8f} | "
              f"held cases {held['objective']:+.8f} | {'eligible' if eligible else 'reject'}",flush=True)
    summary={"source_recording":str(RECORDING.resolve()),"recording_sha256":hashlib.sha256((RECORDING/"terrain_patches.npz").read_bytes()).hexdigest(),
             "seed":seed,"coordinate_steps":STEPS,"limits":LIMITS,"patches":len(patches),
             "train_scenarios":18,"held_scenarios":12,"baseline_fast_speed_error":baseline_error,
             "torch_version":str(torch.__version__),"numpy_version":np.__version__,"proposals":proposals,
             "objective":"scenario-balanced coverage gain + 0.5 * difficult-coverage gain - 2 * protected-speed loss",
             "note":"Held scenarios screen four final proposals; selecting among them uses that holdout. "
                    "All are recorded known challenge cases, not unseen maps. Fixed-patch guards cannot guarantee "
                    "preservation on new routes. Original centre cells and all neural parameters remain fixed."}
    (output/"screen_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    plot_masks(output,original,proposals)
    return summary


def evaluate(output, screen_summary, count):
    if (screen_summary["torch_version"],screen_summary["numpy_version"])!=(str(torch.__version__),np.__version__):
        raise ValueError("Use the screen's original library versions for this mission comparison.")
    original=np.load(output/"starting_teacher_candidate.npy",allow_pickle=False)
    scenarios=[(m,s) for m in range(6) for s in range(5)]
    baseline_rows,baseline_record=cached_reference(original,scenarios)
    baseline=float(np.mean([r["fitness"] for r in baseline_rows]))
    baseline_folder=output/"baseline"
    baseline_folder.mkdir(exist_ok=True)
    write_csv(baseline_folder/"teacher.csv",baseline_rows)
    (baseline_folder/"teacher_routes.json").write_text(json.dumps(baseline_record.data),encoding="utf-8")
    prior=historical_runs()
    prior[fingerprint(original)]={"scores":baseline_folder/"teacher.csv","routes":baseline_folder/"teacher_routes.json"}
    # Also recognize completed work from the ongoing independent blend study.
    for study in MASK_RESULTS.glob("all_mask_blends_*/settings.json"):
        settings=json.loads(study.read_text())
        if (settings["torch_version"],settings["numpy_version"])!=(str(torch.__version__),np.__version__): continue
        for completed in study.parent.glob("*/*/teacher.csv"):
            candidate_file=completed.parent/"candidate.npy"
            if candidate_file.exists():
                prior[fingerprint(np.load(candidate_file,allow_pickle=False))]={"scores":completed,"routes":completed.parent/"teacher_routes.json"}
    ranked=sorted([p for p in screen_summary["proposals"] if p["eligible"]],key=lambda p:p["rank_score"],reverse=True)[:count]
    best,best_candidate,winner=baseline,original.copy(),"baseline"
    trials=[]
    for proposal in ranked:
        folder=output/proposal["folder"]
        candidate=np.load(folder/"candidate.npy",allow_pickle=False)
        assert fingerprint(candidate)==proposal["candidate_fingerprint"]
        cached=prior.get(proposal["candidate_fingerprint"])
        if cached:
            import shutil
            rows=read_scores(cached["scores"])
            shutil.copy2(cached["scores"],folder/"teacher.csv")
            shutil.copy2(cached["routes"],folder/"teacher_routes.json")
            print("Reusing previously evaluated identical candidate:",folder.name,flush=True)
        else:
            print(f"Full mission test: {folder.name} on all 30 cases",flush=True)
            rows=run_checkpointed(candidate,folder,scenarios)
        fitness=float(np.mean([r["fitness"] for r in rows]))
        row={"mask_index":proposal["mask_index"],"fitness":fitness,"collected":sum(r["collected"] for r in rows),
             "difference_from_baseline":fitness-baseline,"candidate_fingerprint":proposal["candidate_fingerprint"]}
        trials.append(row)
        if fitness<best:
            best,best_candidate,winner=fitness,candidate.copy(),folder.name
        np.save(output/"best_teacher_candidate.npy",best_candidate)
        (output/"mission_summary.json").write_text(json.dumps({"baseline_fitness":baseline,"baseline_collected":sum(r["collected"] for r in baseline_rows),
            "winner":winner,"best_fitness":best,"trials":trials,"complete":len(trials)==len(ranked),
            "actual_network_evaluated":False,"note":"Teacher override only; neural weights are unchanged. "
                "Each proposal changes one mask; four proposals are not combined. Known challenge cases."},indent=2),encoding="utf-8")
        print(f"Mission: mask {proposal['mask_index']} | {fitness:.9f} | best {best:.9f}",flush=True)
    if not ranked:
        np.save(output/"best_teacher_candidate.npy",original)
        (output/"mission_summary.json").write_text(json.dumps({"winner":"baseline","best_fitness":baseline,
            "complete":True,"trials":[],"note":"No proposal passed the recorded-patch guards on both splits; no new missions run."},indent=2),encoding="utf-8")
    print(f"Retained teacher: {winner} | {best:.9f}",flush=True)


def evaluate_network(output, screen_summary, count):
    """Transfer the learned cell adjustments onto the saved network champion."""
    source=json.loads((REFERENCE/"summary.json").read_text())
    if (source["torch_version"],source["numpy_version"])!=(str(torch.__version__),np.__version__):
        raise ValueError("The cached network baseline uses different libraries.")
    if source["retained_network"]!="modified mask":
        raise ValueError("Network reference needs an explicit matching baseline score.")
    baseline_rows=read_scores(REFERENCE/"mask_network.csv")
    baseline=float(np.mean([r["fitness"] for r in baseline_rows]))
    assert abs(baseline-source["arms"]["mask_network"]["fitness"])<1e-12
    original=np.load(REFERENCE/"best_network_candidate.npy",allow_pickle=False)
    teacher_original=np.load(output/"starting_teacher_candidate.npy",allow_pickle=False)
    network_folder=output/"network"
    network_folder.mkdir(exist_ok=True)
    np.save(network_folder/"starting_candidate.npy",original)
    baseline_folder=network_folder/"baseline"
    baseline_folder.mkdir(exist_ok=True)
    write_csv(baseline_folder/"network.csv",baseline_rows)
    lower,upper=(np.asarray(b) for b in udp.get_bounds())
    scenarios=[(m,s) for m in range(6) for s in range(5)]
    ranked=sorted([p for p in screen_summary["proposals"] if p["eligible"]],key=lambda p:p["rank_score"],reverse=True)[:count]
    best,best_candidate,winner=baseline,original.copy(),"baseline"
    trials=[]
    for proposal in ranked:
        mode=proposal["mask_index"]
        first,last=121*mode,121*(mode+1)
        teacher_proposal=np.load(output/proposal["folder"]/"candidate.npy",allow_pickle=False)
        delta=teacher_proposal[first:last]-teacher_original[first:last]
        candidate=original.copy()
        # Preserve the existing NN champion's mask improvements and add only
        # the small coordinate changes learned from the teacher recordings.
        candidate[first:last]=(candidate[first:last]+delta).astype(np.float32)
        assert np.array_equal(candidate[:first],original[:first]) and np.array_equal(candidate[last:],original[last:])
        assert candidate[first+60]==original[first+60]
        assert np.isfinite(candidate).all() and np.all(candidate>=lower) and np.all(candidate<=upper)
        assert np.array_equal(candidate,np.asarray(Rover(candidate.copy()).chromosome))
        folder=network_folder/proposal["folder"]
        folder.mkdir(exist_ok=True)
        np.save(folder/"candidate.npy",candidate)
        print(f"Actual network: small cell adjustments to mask {mode}, all 30 cases",flush=True)
        def run_network(rover,m,s,record,unused_horizon):
            with torch.no_grad():
                return udp.run_single_scenario(rover,m,s,record)
        rows=run_checkpointed(candidate,folder,scenarios,scenario_runner=run_network,result_prefix="network")
        fitness=float(np.mean([r["fitness"] for r in rows]))
        row={"mask_index":mode,"fitness":fitness,"collected":sum(r["collected"] for r in rows),
             "difference_from_baseline":fitness-baseline,"candidate_fingerprint":fingerprint(candidate),
             "maximum_cell_change_from_network_baseline":float(abs(candidate[first:last]-original[first:last]).max())}
        trials.append(row)
        if fitness<best:
            best,best_candidate,winner=fitness,candidate.copy(),proposal["folder"]
        np.save(output/"best_network_candidate.npy",best_candidate)
        (output/"network_summary.json").write_text(json.dumps({"baseline_fitness":baseline,
            "baseline_collected":sum(r["collected"] for r in baseline_rows),"winner":winner,"best_fitness":best,
            "trials":trials,"complete":len(trials)==len(ranked),"torch_version":str(torch.__version__),"numpy_version":np.__version__,
            "note":"Actual saved controller, no steering override and no neural training. Coordinate deltas "
            "are added to its existing champion masks; other masks and NN parameters remain unchanged. "
            "The patch-screen guarantees concern the original teacher masks, not these new network routes."},indent=2),encoding="utf-8")
        print(f"Network mask {mode}: {fitness:.9f} | best {best:.9f}",flush=True)
    if not ranked:
        np.save(output/"best_network_candidate.npy",original)
        (output/"network_summary.json").write_text(json.dumps({"winner":"baseline","best_fitness":baseline,
            "complete":True,"trials":[],"actual_network_evaluated":False,
            "note":"No proposal passed screening; no new network missions run."},indent=2),encoding="utf-8")
    print(f"Retained network: {winner} | {best:.9f}",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--resume",type=Path,help="Reuse an existing screen and continue full mission checkpoints.")
    parser.add_argument("--screen-only",action="store_true")
    parser.add_argument("--evaluate-top",type=int,choices=range(1,5),default=1)
    parser.add_argument("--seed",type=int,default=44)
    parser.add_argument("--network-only",action="store_true",help="Use an existing screen to test its cell changes with the saved NN champion.")
    args=parser.parse_args()
    if args.output and args.resume: parser.error("Use --output or --resume.")
    if args.network_only and (not args.resume or args.screen_only): parser.error("--network-only requires --resume and cannot use --screen-only.")
    start=perf_counter()
    torch.set_num_threads(1)
    output=args.resume or args.output or MASK_RESULTS/("mask_coverage_"+datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%fZ"))
    print("Results:",output,flush=True)
    summary=json.loads((output/"screen_summary.json").read_text()) if args.resume else screen(output,args.seed)
    if args.network_only:
        evaluate_network(output,summary,args.evaluate_top)
    elif not args.screen_only:
        evaluate(output,summary,args.evaluate_top)
    print(f"Total time: {(perf_counter()-start)/60:.2f} minutes",flush=True)
    if sys.platform=="win32":
        import winsound
        winsound.MessageBeep()


if __name__=="__main__":
    main()
