"""Create a self-contained final candidate, evidence and plots from saved runs."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .controller import ROOT, validate_candidate
from .evaluation import fingerprint, route_check, save_json

ARTIFACTS = Path(__file__).resolve().parent / 'artifacts'


def read_scores(path):
    """Read the older CSV reports into the final module's simple row format."""
    with Path(path).open(newline='', encoding='utf-8-sig') as stream:
        rows = [
            {
                'map': int(r['map']),
                'scenario': int(r['scenario']),
                'fitness': float(r['fitness']),
                'collected': str(r['collected']).lower() in ('true', '1'),
            }
            for r in csv.DictReader(stream)
        ]
    assert len(rows) == 30 and len({(r['map'], r['scenario']) for r in rows}) == 30
    return sorted(rows, key=lambda r: (r['map'], r['scenario']))


def evidence_from_folder(folder):
    """Assemble the 30 atomic case checkpoints written by evaluation.evaluate."""
    folder = Path(folder)
    rows = []
    routes = [[None] * 5 for _ in range(6)]
    for m in range(6):
        for s in range(5):
            case = json.loads((folder / f'case_{m}_{s}.json').read_text())
            route_check(case['score'], case['route'])
            rows.append(case['score'])
            routes[m][s] = case['route']
    return (rows, routes)


def promote_verified(candidate, rows, routes, repeat_rows, repeat_routes, provenance):
    """Copy a verified selection into the delivery without changing old records."""
    candidate = validate_candidate(candidate)
    assert rows == repeat_rows and routes == repeat_routes
    assert len(rows) == 30
    for row in rows:
        route_check(row, routes[row['map'] - 1][row['scenario'] - 1])
    evaluation_identity = provenance.get('evaluation_identity', {})
    simulator_sha = hashlib.sha256((ROOT / 'morphing_udp.py').read_bytes()).hexdigest()
    if evaluation_identity:
        expected_simulator = evaluation_identity.get('simulator_sha256')
        if expected_simulator is None:
            expected_simulator = evaluation_identity['code_sha256']['morphing_udp.py']
        assert expected_simulator == simulator_sha
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    path = ARTIFACTS / 'best_candidate.npy'
    np.save(path, candidate)
    save_json(ARTIFACTS / 'routes.json', routes)
    save_json(ARTIFACTS / 'confirmation_routes.json', repeat_routes)
    for filename, evidence in [
        ('scenarios.csv', rows),
        ('confirmation_scenarios.csv', repeat_rows),
    ]:
        with (ARTIFACTS / filename).open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=['map', 'scenario', 'fitness', 'collected'])
            writer.writeheader()
            writer.writerows(evidence)
    target = json.loads((ROOT / 'docs/project_target.json').read_text())
    mean = float(np.mean([r['fitness'] for r in rows]))
    count = sum((r['collected'] for r in rows))
    metadata = {
        'mean_fitness': mean,
        'mean_scenario_fitness': mean,
        'collected': count,
        'total_scenarios': 30,
        'target': target,
        'score_threshold_met': mean <= target['maximum_mean_fitness'],
        'collection_target_met': count == 30,
        'native_target_reached': count == 30 and mean <= target['maximum_mean_fitness'],
        'public_fitness_verified': bool(provenance.get('public_fitness_verified', False)),
        'target_met': (
            count == 30
            and mean <= target['maximum_mean_fitness']
            and bool(provenance.get('public_fitness_verified', False))
        ),
        'candidate_fingerprint': fingerprint(candidate),
        'candidate_file_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        'file_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        'scores': 'solution/artifacts/scenarios.csv',
        'routes': 'solution/artifacts/routes.json',
        'confirmation': 'solution/artifacts/confirmation_routes.json',
        'confirmation_scores': 'solution/artifacts/confirmation_scenarios.csv',
        'torch_version': evaluation_identity.get('torch_version', str(torch.__version__)),
        'numpy_version': evaluation_identity.get('numpy_version', np.__version__),
        'simulator_sha256': simulator_sha,
        'evaluation_environment': provenance.get('evaluation_environment', 'local'),
        'independent_repeat_exact': True,
        'provenance': provenance,
        'missing_cases': [
            {'map': r['map'], 'scenario': r['scenario']}
            for r in rows
            if not r['collected']
        ],
        'known_cases_only': True,
        'teacher_override': False,
        'physics_modified': False,
    }
    save_json(ARTIFACTS / 'best_candidate.json', metadata)
    plot_artifacts()
    return metadata


def import_protected(path):
    """Prepare delivery evidence from an already verified protected baseline."""
    path = Path(path)
    metadata = json.loads(path.with_suffix('.json').read_text())
    assert hashlib.sha256(path.read_bytes()).hexdigest() == metadata['file_sha256']
    candidate = np.load(path, allow_pickle=False)
    assert fingerprint(candidate) == metadata['candidate_fingerprint']
    assert metadata['torch_version'] == str(torch.__version__) and metadata['numpy_version'] == np.__version__
    rows = read_scores(ROOT / metadata['scores'])
    routes = json.loads((ROOT / metadata['routes']).read_text())
    repeat_route_path = ROOT / metadata['confirmation']
    repeat_score_path = (
        ROOT / metadata['confirmation_scores']
        if 'confirmation_scores' in metadata
        else repeat_route_path.with_name('network.csv')
    )
    if not repeat_score_path.exists():
        repeat_score_path = repeat_route_path.with_name('scenarios.csv')
    if not repeat_score_path.exists():
        repeat_score_path = ROOT / metadata['scores']
    repeat_rows = read_scores(repeat_score_path)
    repeat_routes = json.loads(repeat_route_path.read_text())
    return promote_verified(
        candidate,
        rows,
        routes,
        repeat_rows,
        repeat_routes,
        {'protected_source': str(path.relative_to(ROOT)), 'original_metadata': metadata},
    )


def verify_artifacts():
    """Verify the delivered chromosome and both saved runs without new missions."""
    path = ARTIFACTS / 'best_candidate.npy'
    candidate = validate_candidate(np.load(path, allow_pickle=False))
    metadata = json.loads(path.with_suffix('.json').read_text())
    assert fingerprint(candidate) == metadata['candidate_fingerprint']
    assert hashlib.sha256(path.read_bytes()).hexdigest() == metadata['file_sha256']
    assert hashlib.sha256((ROOT / 'morphing_udp.py').read_bytes()).hexdigest() == metadata['simulator_sha256']
    rows = read_scores(ARTIFACTS / 'scenarios.csv')
    repeat_rows = read_scores(ARTIFACTS / 'confirmation_scenarios.csv')
    routes = json.loads((ARTIFACTS / 'routes.json').read_text())
    repeat_routes = json.loads((ARTIFACTS / 'confirmation_routes.json').read_text())
    assert rows == repeat_rows and routes == repeat_routes
    errors = [
        route_check(row, routes[row['map'] - 1][row['scenario'] - 1])[
            'maximum_score_error'
        ]
        for row in rows
    ]
    assert sum((row['collected'] for row in rows)) == metadata['collected']
    assert abs(np.mean([row['fitness'] for row in rows]) - metadata['mean_fitness']) < 1e-12
    native_goal = (
        metadata['collected'] == 30
        and metadata['mean_fitness'] <= metadata['target']['maximum_mean_fitness']
    )
    assert metadata['target_met'] == (native_goal and metadata['public_fitness_verified'])
    return {
        'candidate_sha256_valid': True,
        'native_format_valid': True,
        'independent_saved_runs_exact': True,
        'saved_cases_verified': 60,
        'maximum_reconstructed_score_error': max(errors),
        'native_missions_run': 0,
        'stored_result': metadata,
    }


def plot_artifacts(show=False):
    """Plot saved evidence, optionally in interactive windows; no missions run."""
    import matplotlib

    if not show:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from morphing_udp import udp, SCENARIO_POSITIONS

    routes = json.loads((ARTIFACTS / 'routes.json').read_text())
    rows = read_scores(ARTIFACTS / 'scenarios.csv')
    fig, axes = plt.subplots(6, 5, figsize=(14, 17), layout='constrained')
    fig.canvas.manager.set_window_title('Final rover - 30 saved journeys')
    for row in rows:
        m, s = (row['map'] - 1, row['scenario'] - 1)
        ax = axes[m, s]
        route = routes[m][s]
        ax.imshow(udp.env.heightmaps[m].flip(0), origin='lower', cmap='terrain')
        ax.plot(route['x'], route['y'], color='black', linewidth=0.8)
        ax.scatter(route['x'][0], route['y'][0], c='blue', s=12)
        ax.scatter(route['x'][-1], route['y'][-1], c='orange', s=12)
        target = SCENARIO_POSITIONS[m][s][2:4]
        ax.scatter(float(target[0]), float(target[1]), c='red', marker='d', s=18)
        ax.set_title(
            f"M{m + 1} S{s + 1}: {('collected' if row['collected'] else 'missed')} | {row['fitness']:.3f}",
            fontsize=8,
        )
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle('Native saved rover: blue start, orange finish, red sample', fontsize=13)
    fig.savefig(ARTIFACTS / 'trajectories.png', dpi=140)
    if not show:
        plt.close(fig)
    forms = np.load(ARTIFACTS / 'best_candidate.npy', allow_pickle=False)[:484].reshape(4, 11, 11)
    fig, axes = plt.subplots(1, 4, figsize=(11, 3), layout='constrained')
    fig.canvas.manager.set_window_title('Final rover - four form masks')
    for i, ax in enumerate(axes):
        image = ax.imshow(forms[i], cmap='terrain')
        ax.set_title(f'Form {i}')
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(image, ax=ax, shrink=0.75)
    fig.savefig(ARTIFACTS / 'masks.png', dpi=150)
    if not show:
        plt.close(fig)
    else:
        progress = ARTIFACTS / 'optimization_progress.png'
        if progress.exists():
            fig, ax = plt.subplots(figsize=(10, 6), layout='constrained')
            fig.canvas.manager.set_window_title('Differential Evolution - saved progress')
            ax.imshow(plt.imread(progress))
            ax.axis('off')
        plt.show()
