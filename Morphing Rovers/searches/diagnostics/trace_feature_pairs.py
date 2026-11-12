"""Trace five selected feature-neighbour pairs through the fixed source NN.

Reconstruct saved sensor observations; validate a recorded, explicit forward
against native Controller.forward and saved features. No training or journeys.
Use 90 reference snapshots to contextualize activation saturation.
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

SEARCHES = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SEARCHES), str(SEARCHES / "predictive")]
import train_four_step_steering as original
from inspect_steering_representation import load_examples, REFERENCE
from morphing_udp import Rover, udp

PREVIOUS = original.PREDICTIVE_RESULTS / "steering_representation_20261110_180245_949921Z"
ACTIVATIONS = [
    ("conv1_hardsigmoid", "conv1_raw", "terrain_act1", 1/6),
    ("state_tanh", "state_linear", "state_act2", 1.),
    ("conv2_hardtanh", "conv2_raw", "terrain_act3", 1.),
    ("merged_sigmoid", "combined_sum", "combined_act4", .25),
    ("final_tanh", "recurrent_sum", "final_features", 1.),
]


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def rms(value):
    return float(np.sqrt(np.mean(np.asarray(value,dtype=np.float64)**2)))


def record_forward(controller, landscape, state, memory):
    """Mirror native order, retaining each intermediate; no parameter changes."""
    t = {"terrain_input":landscape.reshape(1,1,89,89),"state_input":state.reshape(1,9),
         "memory_input":memory.reshape(1,40)}
    t["conv1_raw"] = controller.conv(t["terrain_input"])
    t["state_linear"] = controller.inp(t["state_input"])
    t["terrain_act1"] = controller.activation1(t["conv1_raw"])
    t["state_act2"] = controller.activation2(t["state_linear"])
    t["pool1"] = controller.pool1(t["terrain_act1"])
    t["conv2_raw"] = controller.conv2(t["pool1"])
    t["terrain_act3"] = controller.activation3(t["conv2_raw"])
    t["pool2_flat"] = controller.pool2(t["terrain_act3"]).flatten(1)
    t["terrain_dense"] = controller.lin2(t["pool2_flat"])
    t["state_dense"] = controller.lin3(t["state_act2"])
    t["combined_sum"] = t["terrain_dense"] + t["state_dense"]
    t["combined_act4"] = controller.activation4(t["combined_sum"])
    t["hidden_lin4"] = controller.lin4(t["combined_act4"])
    t["memory_dense"] = controller.recurr(t["memory_input"])
    t["recurrent_sum"] = t["hidden_lin4"] + t["memory_dense"]
    t["final_features"] = controller.activation5(t["recurrent_sum"])
    t["raw_output"] = controller.output(t["final_features"])
    t["raw_steering"] = t["raw_output"][:,1]
    t["steering"] = t["raw_steering"].clamp(-1,1)
    return {key:value.detach().cpu().numpy().copy() for key,value in t.items()}


def saturation(name, trace):
    """Fraction with local derivative at most 5% of that activation's maximum."""
    if name == "conv1_hardsigmoid":
        slope_ratio = ((trace["conv1_raw"] > -3) & (trace["conv1_raw"] < 3)).astype(float)
    elif name == "conv2_hardtanh":
        slope_ratio = ((trace["conv2_raw"] > -1) & (trace["conv2_raw"] < 1)).astype(float)
    elif name == "merged_sigmoid":
        y = trace["combined_act4"].astype(float)
        slope_ratio = 4*y*(1-y)
    else:
        y = trace["state_act2" if name == "state_tanh" else "final_features"].astype(float)
        slope_ratio = 1-y*y
    return {"low_slope_fraction":float(np.mean(slope_ratio<=.05)),
            "mean_fraction_of_maximum_slope":float(np.mean(slope_ratio))}


def pair_activation(name, pre, post, max_slope, a, b):
    before,after = a[pre]-b[pre],a[post]-b[post]
    initial,final = rms(before),rms(after)
    changed = abs(before)>1e-7
    return {"activation":name,"pre_difference_rms":initial,"post_difference_rms":final,
            "difference_retention":final/max(initial,1e-15),
            "retention_fraction_of_maximum_slope":final/max(initial*max_slope,1e-15),
            "changed_coordinates_becoming_equal_fraction":float(np.mean((abs(after[changed])<=1e-7))) if changed.any() else 0.,
            "low_slope_fraction":.5*(saturation(name,a)["low_slope_fraction"]+saturation(name,b)["low_slope_fraction"])}


def sum_comparison(left,right,a,b):
    first=(a[left]-b[left]).astype(float).flatten()
    second=(a[right]-b[right]).astype(float).flatten()
    norm_a,norm_b=np.linalg.norm(first),np.linalg.norm(second)
    return {"left_difference_rms":rms(first),"right_difference_rms":rms(second),
            "sum_difference_rms":rms(first+second),
            "difference_alignment_cosine":float(first@second/max(norm_a*norm_b,1e-15)),
            "sum_norm_over_sum_of_norms":float(np.linalg.norm(first+second)/max(norm_a+norm_b,1e-15))}


def main():
    started=perf_counter();torch.set_num_threads(1)
    candidate=np.load(REFERENCE/'starting_candidate.npy',allow_pickle=False)
    identity=original.identity(candidate)
    previous=json.loads((PREVIOUS/'summary.json').read_text())
    assert previous['source_identity']==identity
    assert np.array_equal(candidate[-7:],[0,1,1,2,3,0,2]),"Update stage labels for this activation configuration"
    rows=read_csv(PREVIOUS/'close_feature_teacher_disagreements.csv')
    selected=[];used=set()
    for row in rows:
        i,j=int(row['index_a']),int(row['index_b'])
        if float(row['teacher_gap_degrees'])>=45 and i not in used and j not in used:
            selected.append(row);used.update([i,j])
        if len(selected)==5:break
    assert len(selected)==5
    data,commands=load_examples()
    controller=Rover(candidate.copy()).Control
    before=np.asarray(controller.chromosome).copy()
    reference_indices=[]
    for case in range(30):
        indices=np.flatnonzero(data['case_ids']==case)
        reference_indices.extend([int(indices[0]),int(indices[len(indices)//2]),int(indices[-1])])
    observation_indices=sorted(used|set(reference_indices))
    assert len(reference_indices)==90
    cache={};case_rows={};max_feature_error=0.;max_command_error=0.;max_native_error=0.
    for index in observation_indices:
        case=int(data['case_ids'][index]);m,s=divmod(case,5);step=int(data['step'][index])
        if case not in case_rows:
            case_rows[case]=read_csv(REFERENCE/'cases'/f'map_{m+1}_scenario_{s+1}'/'student_vs_teacher.csv')
        obs=case_rows[case][step-1]
        assert int(obs['step'])==step
        landscape,_=udp.env.extract_local_view(np.array([float(obs['x']),float(obs['y'])]),np.radians(float(obs['heading_degrees'])),m)
        state=torch.from_numpy(data['states'][index]);memory=torch.from_numpy(data['memories'][index])
        with torch.no_grad():
            trace=record_forward(controller,landscape,state,memory)
            mode,turn,features=controller(landscape,state,memory)
        native_error=max(float(np.max(abs(trace['final_features']-features.numpy()))),
                         float(np.max(abs(trace['steering']-turn.numpy()))),
                         abs(float(trace['raw_output'][0,0])-float(mode.item())))
        max_native_error=max(max_native_error,native_error)
        max_feature_error=max(max_feature_error,float(np.max(abs(trace['final_features'].flatten()-data['features'][index]))))
        max_command_error=max(max_command_error,abs(float(trace['steering'].item())-float(commands[index])))
        cache[index]=trace
    assert max_native_error<1e-6 and max_feature_error<1e-5 and max_command_error<2e-6
    assert np.array_equal(before,np.asarray(controller.chromosome))
    output=original.PREDICTIVE_RESULTS/('feature_pair_trace_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%fZ'))
    output.mkdir(parents=True)
    print('Results:',output,flush=True)
    stage_rows=[];activation_rows=[];pairs=[]
    for pair_index,row in enumerate(selected,1):
        i,j=int(row['index_a']),int(row['index_b']);a,b=cache[i],cache[j]
        for stage in a:
            diff=rms(a[stage]-b[stage]);scale=np.sqrt(.5*(rms(a[stage])**2+rms(b[stage])**2))
            stage_rows.append({'pair':pair_index,'stage':stage,'values':int(a[stage].size),
                               'difference_rms':diff,'activation_scale_rms':float(scale),
                               'difference_over_activation_scale':diff/max(float(scale),1e-15)})
        stats=[pair_activation(*entry,a,b) for entry in ACTIVATIONS]
        for stat in stats:activation_rows.append({'pair':pair_index,**stat})
        pairs.append({'pair':pair_index,'observation_a':{key:row[key] for key in ['map_a','scenario_a','step_a','teacher_a','source_command_a']},
                      'observation_b':{key:row[key] for key in ['map_b','scenario_b','step_b','teacher_b','source_command_b']},
                      'feature_rms':float(row['feature_rms']),'teacher_gap_degrees':float(row['teacher_gap_degrees']),
                      'terrain_state_sum':sum_comparison('terrain_dense','state_dense',a,b),
                      'hidden_memory_sum':sum_comparison('hidden_lin4','memory_dense',a,b),
                      'activations':stats})
        np.savez_compressed(output/f'pair_{pair_index}_stages.npz',**{f'a_{key}':value for key,value in a.items()},**{f'b_{key}':value for key,value in b.items()})
    reference_stats=[]
    for name,_,_,_ in ACTIVATIONS:
        stats=[saturation(name,cache[index]) for index in reference_indices]
        pair_stats=[stat for pair in pairs for stat in pair['activations'] if stat['activation']==name]
        reference_stats.append({'activation':name,'reference_snapshots':90,
                                'reference_mean_low_slope_fraction':float(np.mean([r['low_slope_fraction'] for r in stats])),
                                'reference_mean_fraction_of_maximum_slope':float(np.mean([r['mean_fraction_of_maximum_slope'] for r in stats])),
                                'selected_pair_mean_low_slope_fraction':float(np.mean([r['low_slope_fraction'] for r in pair_stats])),
                                'selected_pair_median_normalized_retention':float(np.median([r['retention_fraction_of_maximum_slope'] for r in pair_stats]))})
    original.write_csv(output/'stage_distances.csv',stage_rows)
    original.write_csv(output/'activation_comparisons.csv',activation_rows)
    original.write_csv(output/'reference_activation_stats.csv',reference_stats)
    summary={'source_identity':identity,'selected_pairs':pairs,'reference_activation_stats':reference_stats,
             'selection':'First five closest-feature pairs with teacher gap >=45 degrees and no repeated observation, from prior sorted CSV',
             'reference_selection':'First, middle and last saved observation in each of 30 scenarios',
             'observations_traced':len(cache),'verification':{'explicit_forward_matches_native_maximum_error':max_native_error,
                 'saved_features_reconstructed_maximum_error':max_feature_error,'saved_commands_reconstructed_maximum_error':max_command_error,
                 'parameters_and_architecture_unchanged':True,'no_training_journeys_or_candidate_exports':True},
             'note':'Five deliberately selected illustrative pairs, not a causal ablation or representative estimate of all pairs. '
                    'Raw RMS across differently sized/scaled layers is descriptive, not an information measure. '
                    'Activation retention is also divided by the maximum slope to distinguish rescaling from saturation. '
                    'Saturation or shrinking differences alone does not prove a harmful bottleneck; unaffected coordinates can retain information. '
                    'Reference snapshots are descriptive known-case context, not independent validation.',
             'seconds':perf_counter()-started}
    (output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    labels=['Conv1\nHard sigmoid','State\nTanh','Conv2\nHard tanh','Merged\nSigmoid','Final\nTanh']
    fig,axes=plt.subplots(2,2,figsize=(13,9),layout='constrained')
    matrix=np.array([[r['retention_fraction_of_maximum_slope'] for r in p['activations']] for p in pairs])
    im=axes[0,0].imshow(matrix,vmin=0,vmax=1,cmap='viridis',aspect='auto')
    for y in range(5):
        for x in range(5):axes[0,0].text(x,y,f'{matrix[y,x]:.2f}',ha='center',va='center',color='white' if matrix[y,x]<.5 else 'black')
    axes[0,0].set(xticks=range(5),xticklabels=labels,yticks=range(5),yticklabels=[f'Pair {p}' for p in range(1,6)],title='Selected pairs: activation difference retention\n1 = maximum possible slope; low is stronger contraction')
    fig.colorbar(im,ax=axes[0,0],label='Retention / maximum slope')
    x=np.arange(5)
    axes[0,1].bar(x-.18,[r['reference_mean_low_slope_fraction']*100 for r in reference_stats],.36,label='90 reference snapshots')
    axes[0,1].bar(x+.18,[r['selected_pair_mean_low_slope_fraction']*100 for r in reference_stats],.36,label='Selected pair observations')
    axes[0,1].set(xticks=x,xticklabels=labels,title='Units with slope at most 5% of activation maximum',ylabel='Fraction of units (%)',ylim=(0,100));axes[0,1].legend(fontsize=8)
    first=pairs[0];a,b=cache[int(selected[0]['index_a'])],cache[int(selected[0]['index_b'])]
    low=min(float(a['terrain_input'].min()),float(b['terrain_input'].min()));high=max(float(a['terrain_input'].max()),float(b['terrain_input'].max()))
    for ax,key,trace in [(axes[1,0],'a',a),(axes[1,1],'b',b)]:
        info=first['observation_'+key]
        ax.imshow(trace['terrain_input'].squeeze(),cmap='terrain',vmin=low,vmax=high)
        ax.set(title=f"Pair 1: Map {info['map_'+key]}, scenario {info['scenario_'+key]}, step {info['step_'+key]}\nTeacher {float(info['teacher_'+key])*45:+.1f} degrees; NN {float(info['source_command_'+key])*45:+.1f} degrees",xlabel='Local terrain input column',ylabel='Local terrain input row')
    axes[0,1].grid(axis='y',alpha=.2)
    fig.suptitle('Follow close-feature pairs through the existing NN: no training or new journeys')
    fig.savefig(output/'feature_pair_trace.png',dpi=140);plt.close(fig)
    print(json.dumps(summary,indent=2),flush=True)
    print('Plot:',output/'feature_pair_trace.png',flush=True)


if __name__=='__main__':main()
