"""Teach the current NN steering row from four-step advice on its own journeys.

Only 40 steering weights and one steering bias can change. The NN drives while
labels are collected. Older direct-teacher datasets are not mixed in. Exported
checkpoints receive full journey evaluations; lower training loss is not enough.
"""

import argparse
import csv
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

SEARCHES = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SEARCHES), str(SEARCHES / "diagnostics"), str(SEARCHES / "masks")]
from _paths import MASK_RESULTS, PREDICTIVE_RESULTS, TEACHER_RESULTS
from compare_all_mask_blends import fingerprint, read_scores, run_checkpointed
from diagnose_lost_sample import observe_student
from morphing_udp import Rover, udp

SOURCE = MASK_RESULTS / "mask_coverage_20261106_133215_245804Z"
DIAGNOSTIC = TEACHER_RESULTS / "lost_sample_20261106_142213_453099Z"
DIAGNOSTIC_TEACHER_HASH = "82d883a07452ff77d91676014d0594d3ca048bf3a88dd79a4e2c9c0439fb62b5"


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def identity(candidate):
    files = [SEARCHES.parent / "morphing_udp.py", SEARCHES / "predictive/terrain_lookahead_teacher.py",
             SEARCHES / "predictive/train_predictive_all_scenarios.py"]
    return {"candidate_fingerprint": fingerprint(candidate), "teacher": "four-step", "horizon": 4,
            "torch_version": str(torch.__version__), "numpy_version": np.__version__,
            "source_hashes": {str(p.relative_to(SEARCHES.parent)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}


def load_examples(path, controller, expected_count):
    with np.load(path, allow_pickle=False) as saved:
        arrays = {k:saved[k].copy() for k in saved.files}
    assert arrays["features"].shape == arrays["input_memories"].shape == (expected_count,40)
    assert arrays["states"].shape == (expected_count,9)
    assert arrays["teacher_targets"].shape == arrays["student_commands"].shape == (expected_count,)
    assert all(np.isfinite(a).all() for a in arrays.values())
    assert np.max(abs(arrays["teacher_targets"])) <= 1
    with torch.no_grad():
        predictions = controller.output(torch.from_numpy(arrays["features"]))[:,1].clamp(-1,1).numpy()
    assert np.allclose(predictions,arrays["student_commands"],rtol=0,atol=2e-6)
    return arrays


def collect(candidate, output, settings, baseline_rows, baseline_routes):
    """Each scenario is a checkpoint, so completed observations can be reused."""
    controller = Rover(candidate.copy()).Control
    all_features, all_targets, all_commands, groups, rows = [], [], [], [], []
    for expected in baseline_rows:
        m,s = expected["map"]-1,expected["scenario"]-1
        cached_route = baseline_routes[m][s]
        count = len(cached_route["x"])-1
        folder = output / "cases" / f"map_{m+1}_scenario_{s+1}"
        folder.mkdir(parents=True,exist_ok=True)
        metadata = folder / "case.json"
        case_identity = {**settings,"map":m+1,"scenario":s+1,"examples":count,
                         "baseline_fitness":expected["fitness"],"baseline_collected":expected["collected"]}
        examples_file = folder / "observed_examples.npz"
        if metadata.exists():
            previous = json.loads(metadata.read_text())
            assert previous["identity"] == case_identity
            source = previous["source"]
        elif (m,s) == (0,1) and DIAGNOSTIC.is_dir() and settings["source_hashes"]["searches/predictive/terrain_lookahead_teacher.py"] == DIAGNOSTIC_TEACHER_HASH:
            diagnostic = json.loads((DIAGNOSTIC / "summary.json").read_text())
            assert diagnostic["current_candidate_sha256"] == settings["candidate_fingerprint"]
            assert (diagnostic["torch_version"],diagnostic["numpy_version"]) == (settings["torch_version"],settings["numpy_version"])
            assert diagnostic["verification"]["observer_preserves_all_cached_NN_route_fields_exactly"]
            shutil.copy2(DIAGNOSTIC / "observed_examples.npz",examples_file)
            shutil.copy2(DIAGNOSTIC / "student_vs_teacher.csv",folder / "student_vs_teacher.csv")
            source = "verified_single_case_diagnostic"
        else:
            print(f"Collecting Map {m+1}, Scenario {s+1}: NN drives; teacher observes...",flush=True)
            measurements,arrays,_,_ = observe_student(candidate,m,s,cached_route,expected)
            np.savez_compressed(examples_file,**arrays)
            write_csv(folder / "student_vs_teacher.csv",measurements)
            source = "new_observed_journey"
        arrays = load_examples(examples_file,controller,count)
        metadata.write_text(json.dumps({"identity":case_identity,"source":source},indent=2),encoding="utf-8")
        all_features.append(arrays["features"])
        all_targets.append(arrays["teacher_targets"])
        all_commands.append(arrays["student_commands"])
        groups.append(np.full(count,m*5+s,dtype=np.int64))
        rows.append({"map":m+1,"scenario":s+1,"examples":count,"source":source,
                     "baseline_fitness":expected["fitness"],"baseline_collected":expected["collected"]})
        print(f"Collected {len(rows)}/30 | {count} examples | {source}",flush=True)
    features,targets,commands,case_ids = (np.concatenate(x) for x in [all_features,all_targets,all_commands,groups])
    assert features.shape == (len(targets),40) and set(case_ids) == set(range(30))
    np.savez_compressed(output / "training_examples.npz",features=features,teacher_targets=targets,
                        student_commands=commands,case_ids=case_ids)
    write_csv(output / "collection.csv",rows)
    return torch.from_numpy(features),torch.from_numpy(targets),case_ids,rows


def metrics(weight,bias,features,targets,weights):
    with torch.no_grad():
        raw = F.linear(features,weight.unsqueeze(0),bias.reshape(1)).flatten()
        error = raw.clamp(-1,1)-targets
        return {"raw_mse":float(((raw-targets).square()*weights).sum()),
                "command_mse":float((error.square()*weights).sum()),
                "turn_mae_degrees":float((error.abs()*weights).sum())*45}


def export(candidate,weight,bias):
    rover = Rover(candidate.copy())
    reference = Rover(candidate.copy())
    with torch.no_grad():
        rover.Control.output.weight[1].copy_(weight)
        rover.Control.output.bias[1].copy_(bias)
    # Verify the exact trainable scope, including the other output row.
    for name,parameter in rover.Control.named_parameters():
        old = dict(reference.Control.named_parameters())[name]
        if name == "output.weight":
            assert torch.equal(parameter[0],old[0])
        elif name == "output.bias":
            assert torch.equal(parameter[0],old[0])
        else:
            assert torch.equal(parameter,old),name
    result = np.asarray(rover.chromosome)
    assert np.array_equal(result[:484],candidate[:484]) and np.array_equal(result[-7:],candidate[-7:])
    lower,upper = (np.asarray(b) for b in udp.get_bounds())
    assert np.isfinite(result).all() and np.all(result>=lower) and np.all(result<=upper)
    assert np.array_equal(result,np.asarray(Rover(result.copy()).chromosome))
    return result


def train(candidate,features,targets,case_ids,checkpoints,learning_rate,output):
    controller = Rover(candidate.copy()).Control
    # These are the ONLY two optimizer parameters: 40 values and one scalar.
    weight = torch.nn.Parameter(controller.output.weight[1].detach().clone())
    bias = torch.nn.Parameter(controller.output.bias[1].detach().clone())
    optimizer = torch.optim.Adam([weight,bias],lr=learning_rate)
    # Each of the 30 scenarios contributes equally despite different lengths.
    counts = np.bincount(case_ids,minlength=30)
    weights = torch.tensor(1./(30*counts[case_ids]),dtype=torch.float32)
    assert abs(float(weights.sum())-1.) < 1e-6
    before = metrics(weight,bias,features,targets,weights)
    print("Before training:",before,flush=True)
    history = [{"epoch":0,**before}]
    for epoch in range(1,max(checkpoints)+1):
        raw = F.linear(features,weight.unsqueeze(0),bias.reshape(1)).flatten()
        loss = ((raw-targets).square()*weights).sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            weight.clamp_(-100,100)
            bias.clamp_(-100,100)
        if epoch % 5 == 0 or epoch in checkpoints:
            measurements = metrics(weight,bias,features,targets,weights)
            history.append({"epoch":epoch,**measurements})
        if epoch in checkpoints:
            folder = output / f"epoch_{epoch:03d}"
            folder.mkdir(exist_ok=True)
            trial = export(candidate,weight,bias)
            path = folder / "candidate.npy"
            if path.exists():
                assert np.array_equal(np.load(path,allow_pickle=False),trial), "Training replay differs from saved checkpoint"
            else:
                np.save(path,trial)
            (folder / "fit.json").write_text(json.dumps(measurements,indent=2),encoding="utf-8")
            print(f"Epoch {epoch}: raw MSE {measurements['raw_mse']:.6f} | turn MAE {measurements['turn_mae_degrees']:.2f} degrees",flush=True)
    write_csv(output / "training_history.csv",history)
    return before


def evaluate(candidate,baseline_rows,checkpoints,output):
    baseline = float(np.mean([r["fitness"] for r in baseline_rows]))
    baseline_count = sum(r["collected"] for r in baseline_rows)
    best,best_candidate,winner = baseline,candidate.copy(),"baseline"
    collection_count,collection_fitness = baseline_count,baseline
    collection_candidate,collection_winner = candidate.copy(),"baseline"
    summaries,comparisons = [],[]
    cases = [(r["map"]-1,r["scenario"]-1) for r in baseline_rows]
    for epoch in checkpoints:
        folder = output / f"epoch_{epoch:03d}"
        trial = np.load(folder / "candidate.npy",allow_pickle=False)
        def run_nn(rover,m,s,record,unused_horizon):
            with torch.no_grad():
                return udp.run_single_scenario(rover,m,s,record)
        print(f"Evaluating exported epoch {epoch} on fresh full journeys...",flush=True)
        rows = run_checkpointed(trial,folder,cases,scenario_runner=run_nn,result_prefix="network")
        fitness = float(np.mean([r["fitness"] for r in rows]))
        fit = json.loads((folder / "fit.json").read_text())
        entry = {"epoch":epoch,"fitness":fitness,"collected":sum(r["collected"] for r in rows),
                 "difference_from_baseline":fitness-baseline,"candidate_fingerprint":fingerprint(trial),**fit}
        summaries.append(entry)
        for old,new in zip(baseline_rows,rows):
            assert (old["map"],old["scenario"]) == (new["map"],new["scenario"])
            comparisons.append({"epoch":epoch,"map":old["map"],"scenario":old["scenario"],
                                "baseline_fitness":old["fitness"],"trained_fitness":new["fitness"],
                                "difference":new["fitness"]-old["fitness"],
                                "baseline_collected":old["collected"],"trained_collected":new["collected"]})
        if fitness < best:
            best,best_candidate,winner = fitness,trial.copy(),f"epoch_{epoch:03d}"
        if (entry["collected"],-fitness) > (collection_count,-collection_fitness):
            collection_count,collection_fitness = entry["collected"],fitness
            collection_candidate,collection_winner = trial.copy(),f"epoch_{epoch:03d}"
        np.save(output / "best_candidate.npy",best_candidate)
        np.save(output / "best_collection_candidate.npy",collection_candidate)
        write_csv(output / "scenario_comparison.csv",comparisons)
        summary = {"baseline_fitness":baseline,"baseline_collected":baseline_count,"winner":winner,"best_fitness":best,
                   "collection_winner":collection_winner,"best_collection_count":collection_count,
                   "best_collection_fitness":collection_fitness,
                   "complete":len(summaries)==len(checkpoints),"trials":summaries,
                   "trainable_parameters":41,"masks_fixed":True,"teacher":"four-step, labels on starting NN journeys",
                   "note":"No direct-teacher examples mixed in. Training fits fixed features; full journeys can diverge after updates. "
                          "All examples and checkpoint selection use the same 30 known challenge scenarios, not unseen validation."}
        (output / "summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
        print(f"Epoch {epoch}: fitness {fitness:.9f} | {entry['collected']}/30 samples | retained {winner}",flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--resume",type=Path)
    parser.add_argument("--learning-rate",type=float,default=.0001)
    parser.add_argument("--checkpoints",type=int,nargs='+',default=[25,100])
    parser.add_argument("--collect-only",action="store_true")
    args = parser.parse_args()
    if args.output and args.resume: parser.error("Use --output or --resume.")
    if not np.isfinite(args.learning_rate) or args.learning_rate<=0 or any(e<1 for e in args.checkpoints):
        parser.error("Learning rate and checkpoints must be positive.")
    start = perf_counter()
    torch.set_num_threads(1)
    torch.manual_seed(44)
    candidate = np.load(SOURCE / "best_network_candidate.npy",allow_pickle=False)
    source_summary = json.loads((SOURCE / "network_summary.json").read_text())
    assert fingerprint(candidate) == next(r["candidate_fingerprint"] for r in source_summary["trials"] if r["mask_index"]==2)
    settings = identity(candidate)
    if (source_summary["torch_version"],source_summary["numpy_version"]) != (settings["torch_version"],settings["numpy_version"]):
        raise ValueError("Use the source checkpoint's library versions for this controlled comparison.")
    settings.update(learning_rate=args.learning_rate,checkpoints=sorted(set(args.checkpoints)))
    output = args.resume or args.output or PREDICTIVE_RESULTS / ("four_step_steering_"+datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%fZ"))
    if args.resume:
        assert json.loads((output / "settings.json").read_text()) == settings
    else:
        output.mkdir(parents=True,exist_ok=False)
        (output / "settings.json").write_text(json.dumps(settings,indent=2),encoding="utf-8")
        np.save(output / "starting_candidate.npy",candidate)
    baseline_rows = read_scores(SOURCE / "network/mask_2/network.csv")
    baseline_routes = json.loads((SOURCE / "network/mask_2/network_routes.json").read_text())
    assert abs(np.mean([r["fitness"] for r in baseline_rows])-source_summary["best_fitness"])<1e-12
    print("Results:",output,flush=True)
    features,targets,groups,collection = collect(candidate,output,settings,baseline_rows,baseline_routes)
    print(f"Examples: {len(targets)} | features {tuple(features.shape)} | targets {tuple(targets.shape)}",flush=True)
    (output / "collection_summary.json").write_text(json.dumps({"cases":30,"examples":len(targets),
        "source_fingerprint":fingerprint(candidate),"teacher":"four-step","horizon":4,
        "old_direct_teacher_examples":0,"collection_minutes":(perf_counter()-start)/60,
        "sources":{name:sum(r["source"]==name for r in collection) for name in sorted({r["source"] for r in collection})}},indent=2),encoding="utf-8")
    if not args.collect_only:
        before = train(candidate,features,targets,groups,settings["checkpoints"],args.learning_rate,output)
        summary = evaluate(candidate,baseline_rows,settings["checkpoints"],output)
        summary.update(examples=len(targets),learning_rate=args.learning_rate,before_training=before,
                       torch_version=str(torch.__version__),numpy_version=np.__version__,minutes=(perf_counter()-start)/60)
        (output / "summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(f"Time: {(perf_counter()-start)/60:.2f} minutes | Results: {output}",flush=True)
    if sys.platform == "win32":
        import winsound
        winsound.MessageBeep()


if __name__ == "__main__":
    main()
