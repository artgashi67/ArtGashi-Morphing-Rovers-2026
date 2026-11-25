"""Encode an explainable feedback rule in the original allowed neural network.

The native simulator still calls Controller.forward. This module changes only
the saved chromosome, never the simulator or a forward hook.
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from morphing_udp import Rover, udp


def validate_candidate(candidate):
    """Check the challenge bounds and exact native decode/encode round trip."""
    candidate = np.asarray(candidate, dtype=np.float64)
    lower, upper = map(np.asarray, udp.get_bounds())
    if candidate.shape != (19133,) or not np.isfinite(candidate).all():
        raise ValueError('Expected 19,133 finite chromosome entries.')
    if np.any(candidate < lower) or np.any(candidate > upper):
        raise ValueError('Candidate violates the official bounds.')
    if not np.array_equal(candidate[-7:], np.rint(candidate[-7:])):
        raise ValueError('The seven pooling/activation codes must be integers.')
    if not np.array_equal(candidate, np.asarray(Rover(candidate.copy()).chromosome)):
        raise ValueError('Native decode/export changed the candidate.')
    return candidate


def build_feedback_candidate(source, a=4.0, b=0.0, c=0.0, bias=0.0):
    """Wire u=clip(a*z+b*z_previous+c*u_previous+bias), z=angle_error/pi.

    Latent channel0 stores z; channel1 stores u. Other channels, the terrain
    contribution and other recurrence are zero. Mode output is constant +1.
    Hardtanh in the three state/merged/latent stages preserves z and clips u.
    (a,b,c)=(4,0,0) is proportional steering; (8,-4,1) extrapolates bearing.
    """
    values = np.asarray([a, b, c, bias], dtype=float)
    if not np.isfinite(values).all() or abs(values).max() > 100:
        raise ValueError('Controller coefficients must be finite and in [-100,100].')
    candidate = np.asarray(source, dtype=float).copy()
    candidate[-7:] = [0, 1, 3, 3, 3, 3, 3]
    rover = Rover(candidate)
    with torch.no_grad():
        for parameter in rover.Control.parameters():
            parameter.zero_()
        control = rover.Control
        control.inp.weight[0, 2] = 1.0
        control.lin3.weight[0, 0] = 1.0
        control.lin4.weight[0, 0] = 1.0
        control.lin4.weight[1, 0] = float(a)
        control.lin4.bias[1] = float(bias)
        control.recurr.weight[1, 0] = float(b)
        control.recurr.weight[1, 1] = float(c)
        control.output.weight[1, 1] = 1.0
        control.output.bias[0] = 1.0
    result = validate_candidate(np.asarray(rover.chromosome))
    assert np.array_equal(result[:484], np.asarray(source)[:484])
    return result


def check_feedback_formula(source):
    """Compare the actual native forward output to the stated equation."""
    rng = np.random.default_rng(44)
    states = torch.tensor(rng.uniform(-1, 1, (128, 9)), dtype=torch.float32)
    memories = torch.tensor(rng.uniform(-1, 1, (128, 40)), dtype=torch.float32)
    terrain = torch.zeros((128, 1, 89, 89), dtype=torch.float32)
    errors = []
    for a, b, c, bias in [
        (4.0, 0.0, 0.0, 0.0),
        (8.0, -4.0, 1.0, 0.0),
        (3.0, -0.2, 0.4, 0.05),
    ]:
        model = Rover(build_feedback_candidate(source, a, b, c, bias)).Control
        with torch.no_grad():
            mode, actual, latent = model(terrain, states, memories)
            expected = (
                a * states[:, 2] + b * memories[:, 0] + c * memories[:, 1] + bias
            ).clamp(-1, 1)
        error = float((actual - expected).abs().max())
        assert error < 2e-06 and torch.equal(mode, torch.ones_like(mode))
        assert torch.equal(latent[:, 0], states[:, 2])
        errors.append(error)
    return {
        'native_forward_matches_feedback': True,
        'maximum_error': max(errors),
        'tested_states': 128,
        'teacher_override': False,
        'physics_modified': False,
    }
