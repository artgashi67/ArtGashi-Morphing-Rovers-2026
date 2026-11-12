"""Offline error-by-distance and cross-scenario feature-neighbour diagnostic.

Use one fixed source NN and its existing four-step labels. No new simulator
journeys, fitting, weight changes or candidate exports. Similar features and
different teacher labels do not prove that complete NN inputs are identical.
"""

import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.spatial import cKDTree

SEARCHES = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SEARCHES / "predictive"), str(SEARCHES)]
import train_four_step_steering as original
from _paths import PREDICTIVE_RESULTS
from morphing_udp import Rover

REFERENCE = PREDICTIVE_RESULTS / "four_step_steering_20261106_144038_138607Z"
FEATURE_RMS_THRESHOLD = .02
COMMAND_GAP_THRESHOLD = .5  # normalized turn; 22.5 degrees


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def cross_case_nearest(values, case_ids):
    """Exact nearest observation in another scenario; no adjacent-step matches."""
    neighbours = np.empty(len(values), dtype=np.int64)
    rms = np.empty(len(values))
    for case in range(30):
        selected = np.flatnonzero(case_ids == case)
        others = np.flatnonzero(case_ids != case)
        tree = cKDTree(values[others])
        distances, indices = tree.query(values[selected], k=1, eps=0, workers=1)
        neighbours[selected] = others[indices]
        rms[selected] = distances / np.sqrt(values.shape[1])
    assert np.all(case_ids != case_ids[neighbours])
    return neighbours, rms


def load_examples():
    with np.load(REFERENCE / "training_examples.npz", allow_pickle=False) as saved:
        joined = {key:saved[key].copy() for key in saved.files}
    states, memories, distances, steps, starts, case_ids, features, targets = [],[],[],[],[],[],[],[]
    for case in range(30):
        m,s = divmod(case,5)
        folder = REFERENCE / "cases" / f"map_{m+1}_scenario_{s+1}"
        with np.load(folder / "observed_examples.npz", allow_pickle=False) as saved:
            arrays = {key:saved[key].copy() for key in saved.files}
        with (folder / "student_vs_teacher.csv").open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        count = len(rows)
        assert arrays["states"].shape == (count,9)
        distances.extend(float(r["distance_before"]) for r in rows)
        steps.extend(int(r["step"]) for r in rows)
        starts.extend([float(rows[0]["distance_before"])]*count)
        case_ids.extend([case]*count)
        states.append(arrays["states"]);memories.append(arrays["input_memories"])
        features.append(arrays["features"]);targets.append(arrays["teacher_targets"])
    result = {"states":np.concatenate(states),"memories":np.concatenate(memories),
              "features":np.concatenate(features),"targets":np.concatenate(targets),
              "distance":np.array(distances),"step":np.array(steps),
              "original_distance":np.array(starts),"case_ids":np.array(case_ids)}
    assert np.array_equal(result["features"],joined["features"])
    assert np.array_equal(result["targets"],joined["teacher_targets"])
    assert np.array_equal(result["case_ids"],joined["case_ids"])
    assert np.allclose(result["states"][:,3]*result["original_distance"],result["distance"],rtol=0,atol=.002)
    return result, joined["student_commands"]


def pair_row(i,j,rms,data,commands):
    return {"index_a":int(i),"index_b":int(j),"map_a":int(data["case_ids"][i]//5+1),
            "scenario_a":int(data["case_ids"][i]%5+1),"step_a":int(data["step"][i]),
            "map_b":int(data["case_ids"][j]//5+1),"scenario_b":int(data["case_ids"][j]%5+1),"step_b":int(data["step"][j]),
            "feature_rms":float(rms),"state_rms":float(np.sqrt(np.mean((data["states"][i]-data["states"][j])**2))),
            "memory_rms":float(np.sqrt(np.mean((data["memories"][i]-data["memories"][j])**2))),
            "absolute_distance_a":float(data["distance"][i]),"absolute_distance_b":float(data["distance"][j]),
            "relative_distance_a":float(data["states"][i,3]),"relative_distance_b":float(data["states"][j,3]),
            "original_distance_a":float(data["original_distance"][i]),"original_distance_b":float(data["original_distance"][j]),
            "teacher_a":float(data["targets"][i]),"teacher_b":float(data["targets"][j]),
            "teacher_gap_degrees":float(abs(data["targets"][i]-data["targets"][j])*45),
            "source_command_a":float(commands[i]),"source_command_b":float(commands[j])}


def main():
    started = perf_counter();torch.set_num_threads(1)
    candidate = np.load(REFERENCE / "starting_candidate.npy",allow_pickle=False)
    identity = original.identity(candidate)
    settings = json.loads((REFERENCE / "settings.json").read_text())
    assert all(identity[k] == settings[k] for k in identity), "Source/environment changed"
    data, commands = load_examples()
    controller = Rover(candidate.copy()).Control
    current = Rover(np.load(REFERENCE / "epoch_100/candidate.npy",allow_pickle=False)).Control
    assert all(torch.equal(p,dict(current.named_parameters())[name]) for name,p in controller.named_parameters()
               if name not in ("output.weight","output.bias"))
    with torch.no_grad():
        reconstructed = controller.output(torch.from_numpy(data["features"]))[:,1].clamp(-1,1).numpy()
        current_commands = current.output(torch.from_numpy(data["features"]))[:,1].clamp(-1,1).numpy()
    command_error = float(np.max(abs(reconstructed-commands)))
    assert command_error < 2e-6
    source_error = abs(commands-data["targets"])*45
    current_error = abs(current_commands-data["targets"])*45
    output = PREDICTIVE_RESULTS / ("steering_representation_"+datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%fZ"))
    output.mkdir(parents=True)
    print("Results:",output,flush=True)
    bins=[]
    for lower,upper,label in [(0,11,"<=11"),(11,22,"11-22"),(22,44,"22-44"),(44,88,"44-88"),(88,176,"88-176"),(176,float('inf'),">176")]:
        selected = (data["distance"]>lower)&(data["distance"]<=upper)
        represented = np.unique(data["case_ids"][selected])
        bins.append({"distance_bin":label,"examples":int(selected.sum()),"cases":int(len(represented)),
                     "source_step_mean_turn_mae_degrees":float(source_error[selected].mean()),
                     "source_case_mean_turn_mae_degrees":float(np.mean([source_error[selected&(data['case_ids']==case)].mean() for case in represented])),
                     "current_output_case_mean_turn_mae_degrees":float(np.mean([current_error[selected&(data['case_ids']==case)].mean() for case in represented]))})
    paired=[]
    for case in range(30):
        selected=data['case_ids']==case
        near=selected&(data['distance']<=44);far=selected&(data['distance']>44)
        if near.any() and far.any():
            paired.append({"map":case//5+1,"scenario":case%5+1,"near_examples":int(near.sum()),"far_examples":int(far.sum()),
                           "source_near_mae":float(source_error[near].mean()),"source_far_mae":float(source_error[far].mean()),
                           "source_near_minus_far":float(source_error[near].mean()-source_error[far].mean()),
                           "current_near_mae":float(current_error[near].mean()),"current_far_mae":float(current_error[far].mean())})
    original.write_csv(output/'error_by_distance.csv',bins)
    original.write_csv(output/'within_case_near_far.csv',paired)
    print("Finding exact nearest feature vectors across different scenarios...",flush=True)
    nearest, rms = cross_case_nearest(data['features'].astype(np.float64),data['case_ids'])
    gap = abs(data['targets']-data['targets'][nearest])
    close = rms<=FEATURE_RMS_THRESHOLD
    disagreements = close&(gap>=COMMAND_GAP_THRESHOLD)
    pairs=[];seen=set()
    for i in np.flatnonzero(disagreements):
        j=int(nearest[i]);key=tuple(sorted((int(i),j)))
        if key not in seen:
            seen.add(key);pairs.append(pair_row(int(i),j,rms[i],data,commands))
    pairs.sort(key=lambda row:(row['feature_rms'],-row['teacher_gap_degrees']))
    if pairs:original.write_csv(output/'close_feature_teacher_disagreements.csv',pairs)
    # A separate state-only neighbour check characterizes ambiguity in the nine
    # state values. It intentionally does NOT compare complete terrain/history.
    state_nearest,state_rms=cross_case_nearest(data['states'].astype(np.float64),data['case_ids'])
    state_close=state_rms<=.02
    ratios=np.maximum(data['distance'],data['distance'][state_nearest])/np.maximum(np.minimum(data['distance'],data['distance'][state_nearest]),1e-12)
    relative_gap=abs(data['states'][:,3]-data['states'][state_nearest,3])
    scale_ambiguous=state_close&(ratios>=2)&(relative_gap<=.001)
    scale_pairs=[];seen=set()
    for i in np.flatnonzero(scale_ambiguous):
        j=int(state_nearest[i]);key=tuple(sorted((int(i),j)))
        if key not in seen:
            seen.add(key)
            row=pair_row(int(i),j,float(np.sqrt(np.mean((data['features'][i]-data['features'][j])**2))),data,commands)
            row['absolute_distance_ratio']=float(ratios[i]);scale_pairs.append(row)
    scale_pairs.sort(key=lambda row:row['state_rms'])
    if scale_pairs:original.write_csv(output/'similar_state_different_distance.csv',scale_pairs)
    # For exact duplicate feature vectors only, label spread is a genuine
    # inconsistency for a deterministic output head. Approximate pairs aren't.
    _,inverse,counts=np.unique(data['features'],axis=0,return_inverse=True,return_counts=True)
    duplicate_groups=np.flatnonzero(counts>1)
    conflicting_duplicates=sum(float(np.ptp(data['targets'][inverse==group]))>1e-6 for group in duplicate_groups)
    starts=np.array([data['original_distance'][data['case_ids']==case][0] for case in range(30)])
    summary={"examples":len(commands),"source_identity":identity,
             "dataset_sha256":hashlib.sha256((REFERENCE/'training_examples.npz').read_bytes()).hexdigest(),
             "distance_bins":bins,"paired_case_count":len(paired),
             "source_matched_case_near_mae":float(np.mean([r['source_near_mae'] for r in paired])),
             "source_matched_case_far_mae":float(np.mean([r['source_far_mae'] for r in paired])),
             "source_matched_case_near_minus_far":float(np.mean([r['source_near_minus_far'] for r in paired])),
             "cases_with_larger_near_error":sum(r['source_near_minus_far']>0 for r in paired),
             "feature_neighbours":{"metric":"raw 40-feature Euclidean RMS; exact search; different scenario",
                                   "rms_threshold":FEATURE_RMS_THRESHOLD,"teacher_gap_threshold_degrees":22.5,
                                   "nearest_rms_quantiles":np.quantile(rms,[0,.1,.5,.9,1]).tolist(),
                                   "close_queries":int(close.sum()),"disagreeing_close_queries":int(disagreements.sum()),
                                   "unique_disagreeing_pairs":len(pairs),"examples":pairs[:5]},
             "state_neighbours":{"state_rms_threshold":.02,"relative_distance_gap_maximum":.001,
                                 "absolute_distance_ratio_minimum":2,"scale_ambiguous_queries":int(scale_ambiguous.sum()),
                                 "unique_scale_pairs":len(scale_pairs),"examples":scale_pairs[:5]},
             "exact_duplicate_feature_groups":len(duplicate_groups),"exact_duplicate_groups_with_conflicting_targets":conflicting_duplicates,
             "original_distance_range":[float(starts.min()),float(starts.max())],
             "absolute_distance_range_when_relative_is_002":[float(.02*starts.min()),float(.02*starts.max())],
             "verification":{"joined_features_targets_case_ids_match_per_case_records_exactly":True,
                             "normalized_distance_reconstructs_physical_distance":True,
                             "source_commands_reconstructed_maximum_error":command_error,
                             "all_nearest_neighbours_are_from_other_scenarios":True,
                             "no_training_or_journey_evaluation_or_candidate_changes":True},
             "note":"Teacher disagreement on recorded source states is not journey fitness or route-heading error. "
                    "Current output metrics are counterfactual predictions on source features, not its actual journeys. "
                    "Close features with different targets do not prove indistinguishable full inputs, missing information, "
                    "or incompatible actions; the planner's chosen labels may be discontinuous/nonunique. "
                    "Nine-state comparisons omit terrain and memory. These known-case descriptive comparisons do not establish causality.",
             "seconds":perf_counter()-started}
    save_json(output/'summary.json',summary)
    np.savez_compressed(output/'neighbour_indices.npz',nearest=nearest,feature_rms=rms,teacher_gap=gap,
                        state_nearest=state_nearest,state_rms=state_rms,absolute_distance=data['distance'],
                        relative_distance=data['states'][:,3],case_ids=data['case_ids'],source_error_degrees=source_error)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    x=np.arange(len(bins));width=.36
    axes[0,0].bar(x-width/2,[r['source_case_mean_turn_mae_degrees'] for r in bins],width,label='Source NN on source states')
    axes[0,0].bar(x+width/2,[r['current_output_case_mean_turn_mae_degrees'] for r in bins],width,label='100-update output on same states')
    axes[0,0].set(xticks=x,xticklabels=[r['distance_bin'] for r in bins],xlabel='Absolute distance to sample',ylabel='Case-averaged turn disagreement (degrees)',title='Error by physical distance')
    axes[0,0].legend(fontsize=7)
    axes[0,1].bar(range(len(paired)),[r['source_near_minus_far'] for r in paired])
    axes[0,1].axhline(0,color='black',linewidth=1)
    axes[0,1].set(title='Within-case source error: near minus far',xlabel='Case with both near and far observations',ylabel='Difference (degrees); positive = worse near')
    axes[1,0].hexbin(rms,gap*45,gridsize=40,mincnt=1,bins='log')
    axes[1,0].axvline(.02,color='red',linestyle='--');axes[1,0].axhline(22.5,color='red',linestyle='--')
    axes[1,0].set(title='Nearest features from different scenarios',xlabel='40-feature RMS distance',ylabel='Teacher command difference (degrees)')
    axes[1,1].scatter(data['states'][:,3],data['distance'],s=2,alpha=.12)
    axes[1,1].set(xlim=(0,.1),ylim=(0,min(400,float(data['distance'].max()))),title='Same relative distance can mean different physical ranges',xlabel='Normalized distance input',ylabel='Absolute distance (terrain/history not controlled)')
    for ax in axes.flat:ax.grid(alpha=.2)
    fig.suptitle('Offline representation diagnostic: saved source observations only; no training or new journeys')
    fig.savefig(output/'steering_representation.png',dpi=140);plt.close(fig)
    print(json.dumps(summary,indent=2),flush=True)
    print('Plot:',output/'steering_representation.png',flush=True)


if __name__=='__main__':main()
