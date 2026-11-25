"""Verify a completed Kaggle archive and export its confirmed native winner.

Archive contents are data, never executable instructions. This importer checks
hashes, native chromosomes, all scenario scores and independent saved routes.
It performs no new rover journeys and preserves the original evaluation runtime.
"""

import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import zipfile

import numpy as np
import torch

from .controller import ROOT, validate_candidate
from .evaluation import fingerprint, route_check, save_json
from .report import ARTIFACTS, promote_verified, verify_artifacts


def verify_archive(path):
    """Check every archived file, package provenance and native simulator/data."""
    path = Path(path).resolve()
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError('The result archive contains duplicate names.')
        for name in names:
            parsed = PurePosixPath(name)
            if parsed.is_absolute() or '..' in parsed.parts or '\\' in name or ':' in name:
                raise ValueError(f'Unsafe archive path: {name}')
        manifest = json.loads(archive.read('resume_manifest.json'))
        if set(names) != set(manifest['files']) | {'resume_manifest.json'}:
            raise ValueError('Result archive payload differs from its manifest.')
        for name, expected in manifest['files'].items():
            if hashlib.sha256(archive.read(name)).hexdigest() != expected:
                raise ValueError(f'Result SHA256 mismatch: {name}')
        package_bytes = archive.read('final_campaign_manifest.json')
        if hashlib.sha256(package_bytes).hexdigest() != manifest['package_manifest_sha256']:
            raise ValueError('Original package manifest identity differs.')
        package = json.loads(package_bytes)
        for name, expected in package['files'].items():
            if name == 'morphing_udp.py' or name.startswith('data/'):
                if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
                    raise ValueError(f'Local simulator/data differs: {name}')
    return {
        'archive_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        'files_verified': len(manifest['files']),
        'package_id': manifest['package_id'],
        'package_manifest_sha256': manifest['package_manifest_sha256'],
    }


def read_leader(archive, campaign_name):
    """Reconstruct and cross-check the confirmed all-30 collection leader."""
    prefix = f'campaigns/{campaign_name}'
    summary = json.loads(archive.read(f'{prefix}/summary.json'))
    identity = json.loads(archive.read(f'{prefix}/identity.json'))
    leader = summary['leaders']['collection']
    key = leader['candidate_fingerprint']
    confirmation = summary['independent_confirmations'][key]
    first_folder = f"{prefix}/{leader['folder']}"
    repeat_folder = f"{prefix}/{confirmation['folder']}"
    candidate = validate_candidate(np.load(
        io.BytesIO(archive.read(f'{first_folder}/candidate.npy')), allow_pickle=False
    ))
    if fingerprint(candidate) != key:
        raise ValueError('Selected chromosome fingerprint differs.')
    saved_best = np.load(
        io.BytesIO(archive.read(f'{prefix}/best_collection_candidate.npy')), allow_pickle=False
    )
    if not np.array_equal(candidate, saved_best):
        raise ValueError('Exported best candidate differs from the measured candidate.')
    rows, repeat_rows = [], []
    routes, repeat_routes = [[None] * 5 for _ in range(6)], [[None] * 5 for _ in range(6)]
    errors = []
    for map_index in range(6):
        for scenario_index in range(5):
            filename = f'case_{map_index}_{scenario_index}.json'
            first = json.loads(archive.read(f'{first_folder}/{filename}'))
            repeat = json.loads(archive.read(f'{repeat_folder}/{filename}'))
            if first != repeat:
                raise ValueError(f'Independent scenario evidence differs: {filename}')
            row = first['score']
            if (row['map'], row['scenario']) != (map_index + 1, scenario_index + 1):
                raise ValueError('Scenario labels differ from their archived filenames.')
            check = route_check(row, first['route'])
            errors.append(check['maximum_score_error'])
            rows.append(row)
            repeat_rows.append(repeat['score'])
            routes[map_index][scenario_index] = first['route']
            repeat_routes[map_index][scenario_index] = repeat['route']
    fitness = float(np.mean([row['fitness'] for row in rows]))
    count = sum(row['collected'] for row in rows)
    if abs(fitness - leader['fitness']) > 1e-12 or count != leader['collected']:
        raise ValueError('Leader summary differs from its 30 measured cases.')
    return {
        'campaign': campaign_name, 'candidate': candidate, 'rows': rows, 'routes': routes,
        'repeat_rows': repeat_rows, 'repeat_routes': repeat_routes,
        'fitness': fitness, 'collected': count, 'identity': identity, 'summary': summary,
        'maximum_reconstructed_score_error': max(errors),
    }


def import_archive(path):
    """Select by collections/fitness, preserve cloud provenance and publish evidence."""
    torch.set_num_threads(1)
    proof = verify_archive(path)
    with zipfile.ZipFile(path) as archive:
        run_status = json.loads(archive.read('run_status.json'))
        results = [read_leader(archive, name) for name in run_status['campaigns']]
    selected = min(results, key=lambda result: (-result['collected'], result['fitness']))
    metadata = promote_verified(
        selected['candidate'], selected['rows'], selected['routes'],
        selected['repeat_rows'], selected['repeat_routes'],
        {
            **proof,
            'stage': 'Completed native mission Differential Evolution',
            'campaign': selected['campaign'],
            'evaluation_environment': 'Kaggle CPU',
            'evaluation_identity': selected['identity'],
            'public_fitness_verified': bool(selected['summary']['target_met']),
        },
    )
    save_json(ARTIFACTS / 'search_summary.json', {
        'selected_campaign': selected['campaign'],
        'campaigns': {result['campaign']: result['summary'] for result in results},
    })
    save_json(ARTIFACTS / 'search_parameters.json', {
        'normalized_coordinates': selected['summary']['leaders']['collection']['point'],
        'scale_factors': (2 ** (2 * np.asarray(selected['summary']['leaders']['collection']['point'][:4]) - 1)).tolist(),
        'blend_factors': selected['summary']['leaders']['collection']['point'][4:8],
        'steering_output_gain': .5 + selected['summary']['leaders']['collection']['point'][8],
        'steering_output_bias': .3 * (selected['summary']['leaders']['collection']['point'][9] - .5),
        'constant_morph_coordinate_ignored': True,
    })
    save_json(ARTIFACTS / 'evaluation_identity.json', selected['identity'])
    save_json(ARTIFACTS / 'import_verification.json', {
        **proof, 'native_missions_run': 0, 'saved_cases_verified': 60 * len(results),
        'independent_scores_and_routes_exact': True,
        'maximum_reconstructed_score_error': max(result['maximum_reconstructed_score_error'] for result in results),
        'selected_fitness': selected['fitness'], 'selected_collected': selected['collected'],
    })
    save_json(ARTIFACTS / 'verification.json', verify_artifacts())
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    args = parser.parse_args()
    result = import_archive(args.archive)
    print(json.dumps({key: result[key] for key in (
        'mean_fitness', 'collected', 'target_met', 'candidate_fingerprint', 'evaluation_environment'
    )}, indent=2))


if __name__ == '__main__':
    main()
