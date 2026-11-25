"""Fit forms to complete spatial routes, rather than truncated rover recordings.

This is a proposal algorithm. It estimates travel time on fixed straight paths;
the official native simulator must decide whether a proposal is actually useful.
No teacher replaces the controller and no physics code is changed here.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from morphing_udp import (
    EPS_C, MAX_DV, MODE_COOLDOWN, SAMPLE_RADIUS, SCENARIO_POSITIONS,
    udp, velocity_function,
)
from .evaluation import BudgetExpired, ROOT, save_json, replace_checkpoint


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _save_arrays(path: Path, **arrays) -> None:
    """Replace a complete NPZ so an interrupted write cannot corrupt the cache."""
    temporary = path.with_suffix(".temporary.npz")
    np.savez_compressed(temporary, **arrays)
    replace_checkpoint(temporary,path)


def build_routes(budget, cachefolder, spacing: float = 2.0) -> list[dict]:
    """Cache all 30 full straight routes using the official rotated terrain view.

    Route nodes are spaced in pixels, with a shorter last interval. Failed old
    journeys' unseen tails are included up to the sample-collection radius.
    Completed cases and partial cases resume only with identical inputs/runtime.
    """
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError("Route spacing must be positive and finite.")
    cachefolder = Path(cachefolder)
    cachefolder.mkdir(parents=True, exist_ok=True)
    identity = {
        "spacing": float(spacing), "torch_version": str(torch.__version__),
        "numpy_version": np.__version__, "simulator_sha256": _digest(ROOT / "morphing_udp.py"),
        "route_code_sha256": _digest(Path(__file__)),
        "map_sha256": {p.name: _digest(p) for p in sorted((ROOT / "data" / "Maps").glob("*.jpg"))},
        "scenario_positions": np.asarray(SCENARIO_POSITIONS).tolist(),
        "end_rule": "straight distance minus SAMPLE_RADIUS; includes failed-route tails",
    }
    identity_path = cachefolder / "identity.json"
    if identity_path.exists():
        if json.loads(identity_path.read_text()) != identity:
            raise ValueError("Spatial cache inputs/runtime differ; use a new cache directory.")
    else:
        save_json(identity_path, identity)
    routes = []
    for case in range(30):
        budget.check()
        map_index, scenario_index = divmod(case, 5)
        endpoints = np.asarray(SCENARIO_POSITIONS[map_index][scenario_index], dtype=np.float64)
        start, target = endpoints[:2], endpoints[2:]
        displacement = target - start
        distance = float(np.linalg.norm(displacement))
        length = max(0.0, distance - SAMPLE_RADIUS)
        arc = np.arange(0.0, length, spacing, dtype=np.float64)
        arc = np.r_[arc, length]
        direction = displacement / distance
        positions = start + arc[:, None] * direction
        heading = float(np.arctan2(direction[1], direction[0]))
        path = cachefolder / f"case_{map_index}_{scenario_index}.npz"
        metadata_path = path.with_suffix(".json")
        partial_path = cachefolder / f"partial_{map_index}_{scenario_index}.npz"
        if path.exists() and metadata_path.exists():
            metadata = json.loads(metadata_path.read_text())
            if metadata["sha256"] != _digest(path):
                raise ValueError(f"Spatial route cache hash changed: {path}")
            with np.load(path, allow_pickle=False) as saved:
                patches = saved["patches"].copy()
                assert np.array_equal(saved["arc"], arc)
        else:
            collected = []
            if partial_path.exists():
                with np.load(partial_path, allow_pickle=False) as saved:
                    assert np.array_equal(saved["arc"], arc)
                    collected = list(saved["patches"].copy())
            try:
                for node in range(len(collected), len(arc)):
                    if node % 8 == 0:
                        budget.check()
                    position = torch.tensor(positions[node], dtype=torch.float32)
                    with torch.no_grad():
                        _, patch = udp.env.extract_local_view(position, heading, map_index)
                    collected.append(patch.detach().cpu().numpy().astype(np.float32, copy=True))
                    if (node + 1) % 256 == 0:
                        _save_arrays(partial_path, arc=arc, patches=np.asarray(collected, dtype=np.float32))
            except BudgetExpired:
                _save_arrays(partial_path, arc=arc, patches=np.asarray(collected, dtype=np.float32))
                raise
            patches = np.asarray(collected, dtype=np.float32)
            _save_arrays(path, arc=arc, positions=positions, patches=patches,
                         start=start, target=target, heading=np.asarray(heading))
            save_json(metadata_path, {"sha256": _digest(path), "case": case,
                                      "map": map_index + 1, "scenario": scenario_index + 1,
                                      "nodes": len(arc), "distance": distance, "length": length,
                                      "heading": heading, "patch_shape": list(patches.shape)})
        assert patches.shape == (len(arc), 11, 11)
        assert np.isfinite(patches).all() and np.allclose(patches[:, 5, 5], 1)
        routes.append({"case": case, "map": map_index + 1, "scenario": scenario_index + 1,
                       "arc": arc, "patches": patches, "distance": distance, "length": length,
                       "heading": heading, "file": str(path.resolve()), "sha256": _digest(path)})
        print(f"Spatial route {case + 1}/30 | {len(arc)} nodes | {length:.1f} pixels", flush=True)
    save_json(cachefolder / "summary.json", {"complete": True, "routes": len(routes),
                                             "nodes": sum(len(r["arc"]) for r in routes),
                                             "identity_sha256": _digest(identity_path)})
    return routes


def speed_matrix(forms: torch.Tensor, patches: torch.Tensor) -> torch.Tensor:
    """Differentiable official mask speeds, output shape [patches, four forms]."""
    forms = forms.reshape(4, 121)
    patches = patches.reshape(-1, 121)
    form_norm = forms.norm(dim=1).clamp_min(1e-12)
    patch_norm = patches.norm(dim=1).clamp_min(1e-12)
    cosine = (patches @ forms.T) / (patch_norm[:, None] * form_norm[None, :])
    unit_distance = (2 - 2 * cosine.clamp(-1, 1)).clamp_min(1e-12).sqrt()
    shape_match = 1 - 0.5 * unit_distance
    luminance = (2 * patch_norm[:, None] * form_norm[None, :] + EPS_C) / (
        patch_norm[:, None].square() + form_norm[None, :].square() + EPS_C)
    mismatch = 2 * (1 - shape_match * luminance.sqrt())
    return 1 / (1 + mismatch.pow(3))


def rollout(arc: np.ndarray, factors: np.ndarray, budget=None) -> dict:
    """Replay native always-request switching on a spatial speed table.

    A movement uses the old form. A switch changes the next movement, with the
    official cooldown counter. Arc-length weights retain every crossed segment,
    including cells crossed partly before and partly after a form change.
    The rollout continues beyond 500 steps to expose the full route's bottleneck.
    """
    arc = np.asarray(arc, dtype=np.float64)
    factors = np.asarray(factors, dtype=np.float64)
    if factors.shape != (len(arc), 4) or len(arc) < 1 or not np.all(np.diff(arc) > 0):
        raise ValueError("Expected increasing route nodes and a [nodes,4] speed table.")
    if not np.isfinite(factors).all() or np.any(factors <= 0):
        raise ValueError("Route speeds must be finite and positive.")
    weights = np.zeros_like(factors)
    position = 0.0
    mode = cooldown = steps = switches = 0
    fractional_time = 0.0
    length = float(arc[-1])
    # The official similarity is in [0,2], hence its speed is at least 1/9.
    maximum_steps = int(np.ceil(9 * length / MAX_DV)) + 16
    while position < length - 1e-10:
        if steps % 64 == 0 and budget is not None:
            budget.check()
        if steps >= maximum_steps:
            raise RuntimeError("Spatial rollout exceeded the physical minimum-speed bound.")
        speeds = np.array([np.interp(position, arc, factors[:, m]) for m in range(4)])
        advance = MAX_DV * speeds[mode]
        end = min(length, position + advance)
        left = position
        node = min(int(np.searchsorted(arc, left, side="right") - 1), len(arc) - 2)
        while left < end - 1e-12:
            right = min(end, arc[node + 1])
            weights[node, mode] += right - left
            left = right
            node += 1
        fractional_time += (end - position) / advance
        if cooldown == 0:
            new_mode = int(np.argmax(speeds))
            if new_mode != mode:
                cooldown = MODE_COOLDOWN + 1
                switches += 1
            mode = new_mode
        cooldown = max(0, cooldown - 1)
        position = end
        steps += 1
    assert abs(float(weights.sum()) - length) < 1e-6
    return {"weights": weights, "steps": steps, "fractional_time": fractional_time,
            "switches": switches}


def fit_masks(source_forms, routes, budget, output, updates=(50, 150, 300),
              learning_rate: float = 0.05, refresh: int = 10) -> list[dict]:
    """Alternate native-policy spatial schedules and inverse-speed form fitting.

    Return checkpoint dictionaries containing float32 ``forms`` and a saved
    ``path``. Only these 484 values change. The caller assembles a controller,
    runs complete official journeys, and chooses whether to keep a proposal.
    Optimizer checkpoints resume exactly; completed source/runtime identities
    and the current full-route assignments are retained on disk.
    """
    checkpoints = tuple(int(u) for u in updates)
    if not checkpoints or tuple(sorted(set(checkpoints))) != checkpoints or min(checkpoints) < 1:
        raise ValueError("Updates must be sorted distinct positive checkpoints.")
    if len(routes) != 30 or refresh < 1 or learning_rate <= 0:
        raise ValueError("Expected all 30 routes, a positive refresh and learning rate.")
    budget.check()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    original = torch.as_tensor(np.asarray(source_forms).reshape(4, 121), dtype=torch.float64).clone()
    if not torch.isfinite(original).all() or torch.any(original[:, 60] <= 0):
        raise ValueError("Source forms must be finite with positive centre cells.")
    identity = {"source_forms_sha256": hashlib.sha256(original.numpy().astype("<f8").tobytes()).hexdigest(),
                "route_sha256": [r["sha256"] for r in routes], "updates": list(checkpoints),
                "learning_rate": learning_rate, "refresh": refresh,
                "torch_version": str(torch.__version__), "numpy_version": np.__version__,
                "source_code_sha256": _digest(Path(__file__)),
                "objective": "inverse-speed time, equal-case fitness, deadline and protected-case losses",
                "deadline_steps": 480, "deadline_mean_weight": 4., "deadline_worst_weight": 2.,
                "protection_weight": 5., "drift_weight": 0.0001,
                "extra_importance_cases": [5, 12], "extra_importance_factor": 3.}
    guard = output / "identity.json"
    if guard.exists():
        if json.loads(guard.read_text()) != identity:
            raise ValueError("Mask-fit inputs/settings changed; use a new output directory.")
    else:
        save_json(guard, identity)
    sizes = [len(r["arc"]) for r in routes]
    offsets = np.r_[0, np.cumsum(sizes)]
    flat = torch.tensor(np.concatenate([r["patches"].reshape(-1, 121) for r in routes]), dtype=torch.float64)
    case_ids = torch.repeat_interleave(torch.arange(30), torch.tensor(sizes))
    distances = torch.tensor([r["distance"] for r in routes], dtype=torch.float64)
    forms = torch.nn.Parameter(original.clone())
    optimizer = torch.optim.Adam([forms], lr=learning_rate)
    state_path = output / "optimizer.pt"
    first_update, log = 0, []
    weights, schedules = None, []
    if state_path.exists():
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        forms.data.copy_(state["forms"])
        optimizer.load_state_dict(state["optimizer"])
        first_update = int(state["update"])
        log = state["log"]
        baseline_times = state["baseline_times"]
        weights = state.get("weights")
        schedules = state.get("schedules", [])
    else:
        with torch.no_grad():
            original_speeds = speed_matrix(original, flat).numpy()
            errors = []
            for i in np.linspace(0, len(flat) - 1, 20, dtype=int):
                actual = np.array([float(velocity_function(m.reshape(11, 11).float(), flat[i].reshape(11, 11).float()))
                                   for m in original])
                errors.append(float(np.max(abs(actual - original_speeds[i]))))
            if max(errors) > 2e-6:
                raise AssertionError(f"Vectorized speed differs from official scalar: {max(errors)}")
        baseline_times = torch.tensor([rollout(r["arc"], original_speeds[a:b], budget)["fractional_time"]
                                       for r, a, b in zip(routes, offsets[:-1], offsets[1:])], dtype=torch.float64)
        save_json(output / "speed_formula_check.json", {"samples": 20, "maximum_error": max(errors)})
    protected = baseline_times <= 480
    importance = torch.ones(30, dtype=torch.float64)
    importance[[5, 12]] = 3.
    importance /= importance.sum()
    def assign(speeds):
        schedules = [rollout(r["arc"], speeds[a:b], budget)
                     for r, a, b in zip(routes, offsets[:-1], offsets[1:])]
        return torch.tensor(np.concatenate([s["weights"] for s in schedules]), dtype=torch.float64), schedules

    def save_state(update):
        temporary = output / "optimizer.temporary.pt"
        torch.save({"forms": forms.detach(), "optimizer": optimizer.state_dict(), "update": update,
                    "log": log, "baseline_times": baseline_times, "weights": weights,
                    "schedules": [{k: s[k] for k in ("steps", "fractional_time", "switches")} for s in schedules]}, temporary)
        replace_checkpoint(temporary,state_path)
        save_json(output / "fit_log.json", log)

    completed_update = first_update
    try:
        for update in range(first_update, checkpoints[-1] + 1):
            budget.check()
            speeds = speed_matrix(forms, flat)
            if weights is None or update % refresh == 0 or update in checkpoints:
                weights, schedules = assign(speeds.detach().numpy())
            patch_times = (weights / (MAX_DV * speeds)).sum(dim=1)
            times = torch.zeros(30, dtype=torch.float64).scatter_add(0, case_ids, patch_times)
            normalized = times * MAX_DV / distances
            overflow = ((times - 480.) / 500.).relu().square()
            protection = ((times / baseline_times.clamp_min(1.) - 1.05).relu().square() * protected).mean()
            drift = ((forms - original).square().sum(1) / original.square().sum(1).clamp_min(1e-12)).mean()
            loss = (importance * normalized).sum() + 4 * overflow.mean() + 2 * overflow.max() + 5 * protection + .0001 * drift
            if update % refresh == 0 or update in checkpoints:
                row = {"update": update, "loss": float(loss.detach()),
                       "mean_normalized_time": float(normalized.detach().mean()),
                       "maximum_proxy_steps": float(times.detach().max()),
                       "estimated_cases_within_500": int((times.detach() <= 500).sum()),
                       "case_proxy_steps": times.detach().tolist(),
                       "rollout_fractional_steps": [s["fractional_time"] for s in schedules],
                       "maximum_cell_change": float((forms - original).detach().abs().max())}
                log = [old for old in log if old["update"] != update] + [row]
                print(f"Spatial fit {update} | mean proxy fitness {row['mean_normalized_time']:.4f} | "
                      f"proxy within 500: {row['estimated_cases_within_500']}/30 | max steps {row['maximum_proxy_steps']:.1f}", flush=True)
                save_state(update)
            if update in checkpoints:
                path = output / f"forms_{update}.npy"
                exported = forms.detach().float().reshape(4, 11, 11).numpy().copy()
                if path.exists():
                    assert np.array_equal(np.load(path, allow_pickle=False), exported)
                else:
                    np.save(path, exported)
                save_json(path.with_suffix(".json"), {"update": update, "forms_sha256": _digest(path),
                                                     "fit": row, "native_validation_required": True})
            if update == checkpoints[-1]:
                break
            optimizer.zero_grad()
            loss.backward()
            if forms.grad is None or not torch.isfinite(forms.grad).all():
                raise FloatingPointError("Mask fit produced non-finite gradients.")
            torch.nn.utils.clip_grad_norm_([forms], 10.)
            optimizer.step()
            with torch.no_grad():
                forms.clamp_(-100, 100)
                forms[:, 60].clamp_(min=1e-6)
            completed_update = update + 1
    except BudgetExpired:
        save_state(completed_update)
        raise
    result = []
    for update in checkpoints:
        path = output / f"forms_{update}.npy"
        if path.exists():
            metadata = json.loads(path.with_suffix(".json").read_text())
            assert metadata["forms_sha256"] == _digest(path)
            result.append({"update": update, "forms": np.load(path, allow_pickle=False),
                           "path": str(path.resolve()), "proxy": metadata["fit"]})
    save_json(output / "summary.json", {"complete": True, "checkpoints": [r["update"] for r in result],
                                        "route_nodes": int(len(flat)), "baseline_proxy_steps": baseline_times.tolist(),
                                        "native_validation_required": True})
    return result
