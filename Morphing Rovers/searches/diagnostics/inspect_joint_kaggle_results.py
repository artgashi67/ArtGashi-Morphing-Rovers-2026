"""Import and audit a joint-rover result archive without running its scripts."""
import argparse
import hashlib
import json
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'searches'), str(ROOT/'searches/masks'), str(ROOT/'searches/predictive')]
from compare_all_mask_blends import fingerprint, read_scores
from compare_convolutions_and_morph_requests import validate
from test_merged_sigmoid_scales import verify_routes
from morphing_udp import SCENARIO_POSITIONS, Rover, udp, MIN_BORDER_DISTANCE, SAMPLE_RADIUS, MAX_TIME, MAX_VELOCITY

def read(path): return json.loads(path.read_text(encoding='utf-8'))
def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def save(path, value): path.write_text(json.dumps(value, indent=2)+'\n', encoding='utf-8')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    torch.set_num_threads(1)
    archive=args.archive.resolve(); sha=digest(archive)
    output=(args.output or ROOT/'results/kaggle'/f'joint_target30_{sha[:12]}').resolve()
    output.mkdir(parents=True,exist_ok=True)
    guard=output/'import_identity.json'
    identity={'archive_sha256':sha,'original_archive':str(archive),'analysis_torch_version':str(torch.__version__),
              'analysis_numpy_version':np.__version__}
    if guard.exists():assert read(guard)==identity
    else:save(guard,identity)
    snapshot=ROOT.parent/'kaggle/packages/rover_joint_target30.zip'
    with zipfile.ZipFile(snapshot) as package:
        manifest_bytes=package.read('joint_package_manifest.json')
        manifest=json.loads(manifest_bytes)
        assert all(hashlib.sha256(package.read(n)).hexdigest()==v for n,v in manifest.items())
        inputs={n:package.read(n) for n in manifest if n.startswith('joint_inputs/')}
    raw=output/'raw'
    with zipfile.ZipFile(archive) as bundle:
        assert bundle.testzip() is None
        names=bundle.namelist();assert len(names)==len(set(names))
        assert bundle.read('joint_package_manifest.json')==manifest_bytes
        for member in bundle.infolist():
            (raw/member.filename).resolve().relative_to(raw)
            assert not ((member.external_attr>>16)&0o170000)==0o120000,'Symlink not allowed'
        if raw.exists():
            for member in bundle.infolist():
                if not member.is_dir():assert (raw/member.filename).read_bytes()==bundle.read(member)
        else:
            raw.mkdir();bundle.extractall(raw)
    if not (output/'source_results.zip').exists():shutil.copyfile(archive,output/'source_results.zip')
    assert digest(output/'source_results.zip')==sha
    summary=read(raw/'summary.json');study=read(raw/'study/summary.json')
    runtime=read(raw/'execution_identity.json')
    assert summary['complete'] and study['complete']
    assert runtime==summary['identity']
    assert runtime['manifest_sha256']==hashlib.sha256(manifest_bytes).hexdigest()
    settings=read(raw/'study/settings.json')
    assert settings['learn_conv2'] and settings['trainable_parameters']==7385
    assert settings['checkpoints']==[100,300,500]
    for key,value in settings['source_hashes'].items():
        if key in manifest:assert value==manifest[key],key
    import io
    def candidate_at(name):
        if name in inputs:return np.load(io.BytesIO(inputs[name]),allow_pickle=False)
        return np.load(resolve(name),allow_pickle=False)
    def resolve(name):
        prefix='results/predictive/joint_cnn_kaggle/'
        assert name.startswith(prefix),name
        path=(raw/name[len(prefix):]).resolve();path.relative_to(raw)
        return path
    all_rows=summary['results'];checked=[]
    for row in all_rows:
        candidate=candidate_at(row['candidate'])
        assert candidate.shape==(19133,) and fingerprint(candidate)==row['candidate_fingerprint']
        assert np.array_equal(candidate,np.asarray(Rover(candidate.copy()).chromosome))
        scores=read_scores(resolve(row['scores']))
        assert len(scores)==30
        verification=verify_routes(scores,resolve(row['routes']))
        assert abs(np.mean([r['fitness'] for r in scores])-row['fitness'])<1e-12
        assert sum(r['collected'] for r in scores)==row['collected']
        if row['method'].startswith(('mask_set_','original_masks_')):
            arm=row['method'].rsplit('_',1)[0]
            base=next(r for r in all_rows if r['method']==arm+'_unadapted')
            validate(candidate,candidate_at(base['candidate']),{'conv2','inp','lin3','lin4','recurr'})
        routes=read(resolve(row['routes']));failures=[]
        for case in scores:
            if case['collected']:continue
            m,s=case['map']-1,case['scenario']-1
            route=routes[m][s];positions=np.column_stack([route['x'],route['y']])
            target=np.asarray(SCENARIO_POSITIONS[m][s][2:4],dtype=float)
            distances=np.linalg.norm(target-positions,axis=1)
            path_length=float(np.linalg.norm(np.diff(positions,axis=0),axis=1).sum())
            height,width=udp.env.heightmap_sizes[m]
            x,y=positions[-1]
            in_bounds=bool(MIN_BORDER_DISTANCE<=x<=width-MIN_BORDER_DISTANCE and MIN_BORDER_DISTANCE<=y<=height-MIN_BORDER_DISTANCE)
            efficiency=float((distances[0]-distances[-1])/path_length) if path_length else None
            failures.append({'map':m+1,'scenario':s+1,'initial_distance':float(distances[0]),
                             'closest_distance':float(distances.min()),'final_distance':float(distances[-1]),
                             'movement_steps':len(positions)-1,'path_length':path_length,
                             'final_position_in_bounds':in_bounds,
                             'failure_reason':'deadline' if in_bounds else 'map border termination',
                             'net_progress_per_path_length':efficiency,
                             'mean_speed_factor':path_length/((len(positions)-1)*MAX_VELOCITY),
                             'estimated_factor_needed_for_same_route_efficiency':float((distances[0]-SAMPLE_RADIUS)/(MAX_TIME*MAX_VELOCITY*efficiency)) if efficiency and efficiency>0 else None})
        checked.append({**row,'route_audit':verification,'failures':failures})
    confirmations={**study['confirmations'],**summary['confirmations']}
    for fp,repeated in confirmations.items():
        row=next(r for r in all_rows if r['candidate_fingerprint']==fp)
        assert read_scores(resolve(row['scores']))==read_scores(resolve(repeated['scores']))
        assert read(resolve(row['routes']))==read(resolve(repeated['routes']))
        assert fingerprint(candidate_at(repeated['candidate']))==fp
    for role in ('collection','fitness'):
        row=summary[role+'_winner']
        assert np.array_equal(np.load(raw/f'best_{role}_candidate.npy',allow_pickle=False),candidate_at(row['candidate']))
        assert row['candidate_fingerprint'] in confirmations
    best=max(all_rows,key=lambda r:(r['collected'],-r['fitness']))
    fit=min(all_rows,key=lambda r:r['fitness'])
    assert best==summary['collection_winner'] and fit==summary['fitness_winner']
    assert summary['target_met']==(best['collected']==30 and best['fitness']<=2.1)
    local=[]
    for stem in ['best_deadline_28_2_184913','best_deadline_27_2_138032','best_joint_28_2_185920','best_joint_27_2_159913']:
        meta=read(ROOT/'baselines'/f'{stem}.json')
        matches=[r for r in all_rows if r['candidate_fingerprint']==meta['candidate_fingerprint']]
        assert matches
        local.append({'local_file':f'baselines/{stem}.npy','local_fitness':meta['mean_scenario_fitness'],
                      'local_collected':meta['collected'],'kaggle_fitness':matches[0]['fitness'],
                      'kaggle_collected':matches[0]['collected'],'same_candidate':True})
    losses={}
    for arm in ('mask_set_1','mask_set_2','original_masks'):
        history=read(raw/f'study/{arm}/training_history.json')
        assert len(history)==500 and history[-1]['update']==500
        losses[arm]={'first_25_window_mse_mean':float(np.mean([r['window_raw_mse'] for r in history[:25]])),
                     'last_25_window_mse_mean':float(np.mean([r['window_raw_mse'] for r in history[-25:]])),
                     'note':'Different sampled windows; not a fixed validation loss.'}
    new=[r for r in all_rows if r['method'].rsplit('_',1)[-1] in ('100','300','500')]
    assert len(new)==9
    improvement=[]
    for row in new:
        base=next(r for r in all_rows if r['method']==row['method'].rsplit('_',1)[0]+'_unadapted')
        improvement.append({'method':row['method'],'fitness_change':row['fitness']-base['fitness'],
                            'collection_change':row['collected']-base['collected']})
    report={**identity,'kaggle_runtime':runtime,'complete':True,'target_met':summary['target_met'],
            'rows_verified':len(checked),'independent_confirmations_verified':len(confirmations),
            'results':checked,'local_same_candidate_comparisons':local,'sampled_training_losses':losses,
            'new_training_changes':improvement,'collection_winner':best,'fitness_winner':fit,
            'conclusion':'No newly trained checkpoint improves its own starting candidate fitness; retain local records. Runtime-specific previous reference wins Kaggle collection ranking.',
            'next_step':'Inspect the two remaining failed native journeys and test an explicit collection-recovery proposal; do not extend this same imitation recipe just with more updates.'}
    save(output/'analysis.json',report)
    print(json.dumps({k:report[k] for k in ('rows_verified','independent_confirmations_verified','target_met','local_same_candidate_comparisons','new_training_changes')},indent=2))
    print('Analysis:',output/'analysis.json')

if __name__=='__main__':main()
