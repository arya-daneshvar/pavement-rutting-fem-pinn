"""Fit reduced neural responses and replay the frozen Cell 235 benchmark."""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd

from predict import (STATIONS, TEMPERATURES, THICKNESS, X, exposure, features, material_coordinates,
                     predict, register, response, rut)

HERE = Path(__file__).resolve().parent
FEM = HERE.parent / 'mnroad_cell235_fem_20261128'
sys.path.insert(0, str(FEM))
from replay import fit_models, paired

ARCHIVE = FEM / 'results'
CUTOFF = pd.Timestamp('2018-10-30')


def train(e, t, z, physics, ridge=.018, thermal_coordinates=False):
    model = dict(physics=physics)
    if thermal_coordinates:
        model['thermal_coordinates'] = True
    p = material_coordinates(model, e, t)
    if physics:
        z = (z + z[:, ::-1]) * e[:, 3:4] / 2
    scale = p.std(0)
    scale[scale < 1e-10] = 1.
    rng = np.random.default_rng(235)
    model.update(mean=p.mean(0), scale=scale,
                 hidden=rng.normal(0, .35, (5, 48)), bias=rng.normal(0, .5, 48))
    h = features(model, e, t)
    model['output'] = h.T @ np.linalg.solve(h @ h.T + ridge*np.eye(len(h)), z)
    return model


def select_response(e, t, z, output):
    """Select response coordinates and regularization on whole stiffness folds."""
    _, groups = np.unique(e, axis=0, return_inverse=True)
    rows = []
    for physics, thermal in ((False, False), (True, False), (True, True)):
        for ridge in (.001, .006, .018, .06, .18):
            for fold in range(5):
                held = groups % 5 == fold
                candidate = train(e[~held], t[~held], z[~held], physics, ridge, thermal)
                predicted = response(candidate, e[held], t[held])
                mse = np.mean((predicted-z[held])**2, axis=1)
                rows.extend(dict(physics=physics, thermal=thermal, ridge=ridge, fold=fold,
                                 profile_mse=x) for x in mse)
    scores = pd.DataFrame(rows)
    scores.to_csv(output/'stiffness_development.csv', index=False)
    means = scores.groupby(['physics','thermal','ridge']).profile_mse.mean()
    chosen = {}
    for physics in (False, True):
        thermal, ridge = means.loc[physics].idxmin()
        chosen[physics] = dict(ridge=float(ridge), thermal_coordinates=bool(thermal))
    return chosen


def export(path, data):
    path.write_text(json.dumps(data, default=lambda a: a.tolist(), allow_nan=False))


def main(output=HERE, extra_grid=None):
    output.mkdir(parents=True, exist_ok=True)
    moduli = pd.read_csv(ARCHIVE/'fwd_moduli.csv').query("lane == 'Inside'").set_index('station')
    e = moduli.loc[STATIONS, ['hma_20_mpa','ccpr_20_mpa','base_mpa','clay_mpa']].to_numpy()
    bank = np.load(ARCHIVE/'truck_kernels.npz')
    z = register(np.array([np.interp(X, bank['x_m'], row)
                          for row in bank['elevation_mm'].reshape(-1, len(bank['x_m']))]))
    ee, tt = np.repeat(e, 3, 0), np.tile(TEMPERATURES, 8)
    if extra_grid is not None:
        files = sorted(extra_grid.glob('case_*.npz'))
        if len(files) != 12:
            raise ValueError(f'Expected the 12 offline training cases, found {len(files)}')
        extra_e, extra_t, extra_z = [], [], []
        for path in files:
            with np.load(path) as case:
                t = case['temperatures_c']
                extra_e.extend(np.tile(case['moduli_mpa'], (len(t), 1)))
                extra_t.extend(t)
                extra_z.extend(case['profile_mm'])
        fit_e = np.concatenate((ee, extra_e))
        fit_t = np.concatenate((tt, extra_t))
        fit_z = np.concatenate((z, extra_z))
    else:
        fit_e, fit_t, fit_z = ee, tt, z
    options = (select_response(fit_e, fit_t, fit_z, output) if extra_grid is not None
               else {False: {}, True: {}})
    # Interpolation test: alternating station-temperature combinations.
    rows = []
    for physics in (False, True):
        for split in range(2):
            held = (np.arange(len(z)) % 2 == split) & (tt == 20)
            keep = np.r_[~held, np.ones(len(fit_z)-len(z), dtype=bool)]
            fitted = train(fit_e[keep], fit_t[keep], fit_z[keep], physics, **options[physics])
            for i, pred in zip(np.flatnonzero(held), response(fitted, ee[held], tt[held])):
                rows.append(dict(physics=physics, station=STATIONS[i//3], temp_c=tt[i],
                                 rmse=np.sqrt(np.mean((pred-z[i])**2)),
                                 relative_l2=np.linalg.norm(pred-z[i])/np.linalg.norm(z[i])))
    pd.DataFrame(rows).to_csv(output/'combination_errors.csv', index=False)
    model = train(fit_e, fit_t, fit_z, True, **options[True])
    emulated = response(model, ee, tt).reshape(8,3,-1)
    original = z.reshape(8,3,-1)
    surface_scale = np.sqrt(np.mean(z**2))
    daily = pd.read_csv(ARCHIVE/'daily_forcing.csv', parse_dates=['day']).set_index('day')
    norm = json.loads((ARCHIVE/'replay_protocol.json').read_text())['normalization']['exposure']
    weights = exposure(daily.passes.to_numpy(), daily.temp_c.to_numpy(), norm)
    scans = pd.read_csv(ARCHIVE/'full_timeline_profiles.csv', parse_dates=['day'])
    scans = scans[scans.model == 'Persistence']
    records = [dict(day=d, station=s, z=g.sort_values('x_m').actual_mm.to_numpy())
               for (d,s),g in scans.groupby(['day','station'])]
    dates = pd.DatetimeIndex(sorted(scans.day.unique()))
    indices = daily.index.get_indexer(dates)-1
    fit, forecast = paired(records, dates, CUTOFF)
    ref, _, _, ref_checkpoints = fit_models(original/surface_scale, weights, indices, fit)
    empirical = np.broadcast_to(ref_checkpoints['field_only_surface_basis_mm'], original.shape)
    field, _, _, _ = fit_models(empirical, weights, indices, fit, neural=False)
    emu, _, par, checkpoints = fit_models(emulated/surface_scale, weights, indices, fit)
    hardening = dict(model, rate=[par['hardening_amplitude'], par['hardening_decay']],
                     norm=norm, surface_scale=surface_scale)
    learned = checkpoints['FEM neural']
    a, b = np.logaddexp(0, learned['rate_parameters'])
    model = dict(hardening, rate=[a,b], correction=learned,
                 first_progress=.5*weights[0].sum())
    export(output/'model.json', model)
    export(output/'hardening.json', hardening)
    errors = []
    times = []
    for day_index in sorted({item[1] for item in forecast}):
        day = dates[day_index]
        inputs = dict(thickness_m=THICKNESS, forecast_day=str(day.date()), stations=[])
        these = [item for item in forecast if item[1]==day_index]
        for d0,d,s,rec,anchor in these:
            forcing = daily.loc[(daily.index >= dates[d0]) & (daily.index < day)]
            inputs['stations'].append(dict(station=int(STATIONS[s]), initial_mm=anchor['z'],
                origin=str(dates[d0].date()), initial_normalized_exposure=weights[:indices[d0]+1].sum(),
                moduli_mpa=e[s], days=forcing[['passes','temp_c']].to_numpy()))
        export(output/f'inputs_{day.date()}.json', inputs)
        start = perf_counter()
        predicted = predict(model, inputs)['stations']
        times.append(perf_counter()-start)
        hard = predict(hardening, inputs)['stations']
        for (d0,d,s,rec,anchor), result, h in zip(these, predicted, hard):
            anchor_z = anchor['z']
            candidates = {name: anchor_z+ref[name][d,s]-ref[name][d0,s]
                          for name in ('Persistence','Field-only neural','FEM hardening','FEM neural')}
            candidates['Field-only hardening'] = anchor_z+field['FEM hardening'][d,s]-field['FEM hardening'][d0,s]
            candidates['FEM-free hardening'] = np.array(h['profile_mm'])
            candidates['FEM-free neural'] = np.array(result['profile_mm'])
            np.testing.assert_allclose(candidates['FEM-free neural'],
                                       anchor_z+emu['FEM neural'][d,s]-emu['FEM neural'][d0,s],
                                       atol=1e-10)
            for name, pred in candidates.items():
                target = rec['z']
                err = np.array(rut(pred))-rut(target)
                errors.append(dict(day=day, station=STATIONS[s], model=name,
                    profile_mse=np.mean((pred-target)**2), inner_error=err[0], outer_error=err[1],
                    fem_neural_mse=np.mean((pred-candidates['FEM neural'])**2)))
    frame = pd.DataFrame(errors)
    frame.to_csv(output/'field_errors.csv', index=False)
    scores = []
    for name,g in frame.groupby('model'):
        scores.append(dict(model=name, station_surveys=len(g),
                           profile_rmse=np.sqrt(g.profile_mse.mean()),
                           rut_rmse=np.sqrt(np.mean(g[['inner_error','outer_error']].to_numpy()**2)),
                           rut_change_rmse=np.sqrt(np.mean(g[['inner_error','outer_error']].to_numpy()**2)),
                           fem_neural_profile_rmse=np.sqrt(g.fem_neural_mse.mean())))
    pd.DataFrame(scores).to_csv(output/'scores.csv', index=False)
    print(pd.DataFrame(scores).to_string(index=False))
    print('In-process seconds per survey:', times)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, default=HERE)
    cli.add_argument('--extra-grid', type=Path)
    args = cli.parse_args()
    main(args.output, args.extra_grid)
