"""NumPy-only Cell 235 profile inference."""
import argparse
import json
from pathlib import Path

import numpy as np

WIDTH = 12 * .3048
X = np.linspace(.20, WIDTH - .20, 181)
STATIONS = np.arange(7650, 8001, 50)
THICKNESS = [.038, .102, .305]
TEMPERATURES = np.array([5., 20., 35.])


def register(z):
    x = X - X.mean()
    return z - z.mean(axis=-1, keepdims=True) - (z @ x)[..., None] * x / (x @ x)


def rut(z):
    depths = []
    for mask in (X < WIDTH / 2, X >= WIDTH / 2):
        x, y = X[mask], z[mask]
        hull = []
        for i in range(len(x)):
            while len(hull) >= 2:
                a, b = hull[-2:]
                if (x[b]-x[a])*(y[i]-y[a]) < (y[b]-y[a])*(x[i]-x[a]):
                    break
                hull.pop()
            hull.append(i)
        depths.append(float((np.interp(x, x[hull], y[hull]) - y).max()))
    return depths


def material_coordinates(model, moduli, temperature):
    inputs = np.column_stack((np.log(moduli), temperature))
    if model['physics']:
        inputs[:, :4] -= inputs[:, 3:4].copy()
    if model.get('thermal_coordinates', False):
        # The lower bound lift receives 80% of the temperature excursion.
        delta = np.clip(inputs[:, 4], 2., 45.) - 20.
        lower_delta = np.clip(20. + .8*(inputs[:, 4]-20.), 2., 45.) - 20.
        inputs[:, 0] -= .070*delta
        inputs[:, 1] -= .047*lower_delta
    return inputs


def features(model, moduli, temperature):
    inputs = material_coordinates(model, moduli, temperature)
    inputs = (inputs - model['mean']) / model['scale']
    return np.column_stack((np.ones(len(inputs)), inputs,
                            np.tanh(inputs @ model['hidden'] + model['bias'])))


def response(model, moduli, temperature):
    z = features(model, moduli, temperature) @ model['output']
    if model['physics']:
        z = (z + z[:, ::-1]) / (2 * moduli[:, 3:4])
    return register(z)


def exposure(passes, temperature, norm):
    weights = np.maximum(0, 1 - abs(np.clip(temperature, 5, 35)[:, None] - TEMPERATURES)/15)
    return passes[:, None] * np.exp(.04*(np.clip(temperature, -15, 45)-20))[:, None] * weights / norm


def daily_exposure(history, norm):
    days = np.asarray(history, dtype=float)
    if days.size == 0:
        days = np.empty((0, 2))
    if days.ndim != 2 or days.shape[1] not in (2, 3):
        raise ValueError('Each day requires passes, temperature and optionally a load multiplier')
    load = days[:, 2] if days.shape[1] == 3 else np.ones(len(days))
    if not np.isfinite(days).all() or (days[:, 0] < 0).any() or (load < 0).any():
        raise ValueError('Daily pass counts and load multipliers must be finite and nonnegative')
    return exposure(days[:, 0] * (load > 0), days[:, 1], norm), load


def predict(model, inputs):
    if not np.allclose(inputs['thickness_m'], THICKNESS, rtol=0, atol=1e-8):
        raise ValueError('Only the Cell 235 layer thicknesses are supported')
    load = float(inputs.get('fixed_footprint_load_multiplier', 1.))
    if not np.isfinite(load) or load < 0:
        raise ValueError('Load multiplier must be finite and nonnegative')
    results = []
    for station in inputs['stations']:
        moduli = np.asarray(station['moduli_mpa'], dtype=float)
        profile = np.asarray(station['initial_mm'], dtype=float)
        w, day_load = daily_exposure(station['days'], model['norm'])
        has_history = 'history_days' in station
        if has_history == ('initial_normalized_exposure' in station):
            raise ValueError('Provide exactly one of history_days and initial_normalized_exposure')
        if has_history:
            historical_weights, _ = daily_exposure(station['history_days'], model['norm'])
            start = float(historical_weights.sum())
        else:
            start = float(station['initial_normalized_exposure'])
        if (moduli.shape != (4,) or not np.isfinite(moduli).all() or (moduli <= 0).any()
                or profile.shape != X.shape or not np.isfinite(profile).all()
                or not np.isfinite(start) or start < 0):
            raise ValueError('Invalid stiffness, profile, or initial exposure')
        progress = start + np.cumsum(w.sum(1)) - .5*w.sum(1)
        a, b = model['rate']
        rate = a * np.exp(-b*progress)
        if 'correction' in model:
            net = model['correction']['network']
            def adjust(h):
                hidden = np.tanh(h[:, None] @ np.asarray(net['0.weight']).T + net['0.bias'])
                return (hidden @ np.asarray(net['2.weight']).T)[:, 0]
            rate *= np.exp(.4*(adjust(progress)-adjust(np.array([model['first_progress']]))[0]))
        basis = response(model, np.tile(moduli, (3, 1)), TEMPERATURES)
        delta = load * (((rate * day_load) @ w) @ basis) / model['surface_scale']
        z = profile + delta
        inner, outer = rut(z)
        results.append(dict(station=station['station'], profile_mm=z.tolist(),
                            inner_rut_mm=inner, outer_rut_mm=outer))
    return dict(x_m=X.tolist(), stations=results)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('model', 'inputs', 'output'):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    result = predict(json.loads(args.model.read_text()), json.loads(args.inputs.read_text()))
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False))
