"""Checkpoint native cases with a runtime identity and a real wall-clock budget."""
import hashlib
import json
import sys
import time
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from morphing_udp import (
    Rover,
    Record,
    udp,
    SCENARIO_POSITIONS,
    MIN_BORDER_DISTANCE,
    SAMPLE_RADIUS,
    MAX_TIME,
    MAX_VELOCITY,
)
from .controller import validate_candidate


def fingerprint(candidate):
    return hashlib.sha256(np.asarray(candidate, dtype='<f8').tobytes()).hexdigest()


def save_json(path, value):
    """Replace one complete checkpoint; do not leave a half-written JSON file."""
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')

    def native(item):
        if isinstance(item, np.generic):
            return item.item()
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, torch.Tensor):
            return item.detach().cpu().tolist()
        raise TypeError(f'Unsupported checkpoint value: {type(item).__name__}')

    temporary.write_text(json.dumps(value, indent=2, default=native) + '\n', encoding='utf-8')
    replace_checkpoint(temporary, path)


def replace_checkpoint(temporary, path):
    """Retry temporary file locks while keeping atomic replacement."""
    for attempt in range(12):
        try:
            Path(temporary).replace(path)
            return
        except PermissionError:
            if attempt == 11:
                raise
            time.sleep(0.05 * (attempt + 1))


class BudgetExpired(RuntimeError):
    pass


class Budget:
    """Each simulator step checks this deadline, not just scenario boundaries."""

    def __init__(self, seconds):
        self.started = perf_counter()
        self.seconds = float(seconds)
        if not 0 < self.seconds <= 1100:
            raise ValueError('Local budget must be between 0 and 1100 seconds.')

    def check(self):
        if perf_counter() - self.started >= self.seconds:
            raise BudgetExpired('Local runtime budget reached; resume checkpoints or use Kaggle.')

    @property
    def elapsed(self):
        return perf_counter() - self.started


def route_check(row, route):
    """Reconstruct collection and score from the recorded official trajectory."""
    m, s = (row['map'] - 1, row['scenario'] - 1)
    positions = np.column_stack([route['x'], route['y']])
    native_target = SCENARIO_POSITIONS[m][s][2:4]
    initial = float((native_target - torch.tensor(positions[0], dtype=torch.float32)).norm())
    remaining = float((native_target - torch.tensor(positions[-1], dtype=torch.float32)).norm())
    height, width = udp.env.heightmap_sizes[m]
    x, y = positions[-1]
    inside = bool(
        MIN_BORDER_DISTANCE <= x <= width - MIN_BORDER_DISTANCE
        and MIN_BORDER_DISTANCE <= y <= height - MIN_BORDER_DISTANCE
    )
    collected = inside and remaining <= SAMPLE_RADIUS
    score = (
        (len(positions) - 2) * MAX_VELOCITY / initial
        if collected
        else (1 + remaining / initial) * MAX_TIME * MAX_VELOCITY / initial
    )
    assert collected == row['collected'] and abs(score - row['fitness']) < 2e-05
    return {
        'steps': len(positions) - 1,
        'final_distance': remaining,
        'collected': collected,
        'in_bounds': inside,
        'maximum_score_error': abs(score - row['fitness']),
    }


def evaluate(candidate, folder, cases, budget):
    """Run only missing native cases; resume requires identical candidate/runtime."""
    budget.check()
    candidate = validate_candidate(candidate)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    cases = [tuple(map(int, p)) for p in cases]
    identity = {
        'candidate_fingerprint': fingerprint(candidate),
        'torch_version': str(torch.__version__),
        'numpy_version': np.__version__,
        'simulator_sha256': hashlib.sha256((ROOT / 'morphing_udp.py').read_bytes()).hexdigest(),
        'cases': [list(p) for p in cases],
        'data_sha256': {
            p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((ROOT / 'data').rglob('*'))
            if p.is_file()
        },
    }
    guard = folder / 'identity.json'
    if guard.exists():
        assert json.loads(guard.read_text()) == identity
    else:
        save_json(guard, identity)
    # An interruption can occur between the identity write and the NPY write.
    candidate_path = folder / 'candidate.npy'
    if candidate_path.exists():
        assert fingerprint(np.load(candidate_path, allow_pickle=False)) == fingerprint(candidate)
    else:
        np.save(candidate_path, candidate)
    rows = []
    for m, s in cases:
        path = folder / f'case_{m}_{s}.json'
        if path.exists():
            saved = json.loads(path.read_text())
            route_check(saved['score'], saved['route'])
            rows.append(saved['score'])
            continue
        budget.check()
        rover = Rover(candidate.copy())
        record = Record()
        handle = rover.Control.register_forward_pre_hook(lambda *_: budget.check())
        try:
            with torch.no_grad():
                raw = udp.run_single_scenario(rover, m, s, record)
        finally:
            handle.remove()
        route = dict(record[m][s])
        height, width = udp.env.heightmap_sizes[m]
        final = np.asarray([route['x'][-1], route['y'][-1]])
        native_remaining = float(
            (
                SCENARIO_POSITIONS[m][s][2:4]
                - torch.tensor(final, dtype=torch.float32)
            ).norm()
        )
        collected = bool(
            MIN_BORDER_DISTANCE <= final[0] <= width - MIN_BORDER_DISTANCE
            and MIN_BORDER_DISTANCE <= final[1] <= height - MIN_BORDER_DISTANCE
            and native_remaining <= SAMPLE_RADIUS
        )
        row = {
            'map': m + 1,
            'scenario': s + 1,
            'fitness': float((1 + raw[0]) * raw[1]),
            'collected': collected,
        }
        check = route_check(row, route)
        save_json(path, {'score': row, 'route': route, 'verification': check})
        rows.append(row)
    result = {
        'fitness': float(np.mean([r['fitness'] for r in rows])),
        'collected': sum((r['collected'] for r in rows)),
        'cases': len(rows),
        'candidate_fingerprint': identity['candidate_fingerprint'],
        'scores': rows,
        'candidate': str((folder / 'candidate.npy').resolve()),
        'folder': str(folder.resolve()),
    }
    save_json(folder / 'summary.json', result)
    return result
