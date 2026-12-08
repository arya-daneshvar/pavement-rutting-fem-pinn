"""Carry pre-origin pressure and strain calibrations into the ALPS replay."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from predict import X, predict, rut
from train import ARCHIVE, CUTOFF

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'mnroad_cell235_dynamic_20261205'))
import run as dynamic

SCALES = [.67, .82, 1., 1.22, 1.5]
GROUPS = {'pressure': ['235PG002'], 'strain': dynamic.CHANNELS[:4]}


def simulate(wave, kernel):
    predicted = np.empty(len(wave))
    for channel, indices in wave.groupby('sensor').indices.items():
        d = wave.distance_m.to_numpy()[indices]
        traces = kernel[dynamic.CHANNELS.index(channel)]
        predicted[indices] = sum(np.interp(d-a, dynamic.GRID, v, left=0, right=0)
                                 for a, v in zip(dynamic.AXLES, traces))
    return predicted


def main():
    directory = dynamic.HERE/'final_results'
    inventory = pd.read_csv(directory/'pass_inventory.csv').groupby('date').first()
    waves = pd.read_csv(directory/'waveforms.csv.gz')
    sensors = dynamic.sheet(dynamic.DEFAULT_DATA, 'Sensor Locations').set_index('SENSOR_ID').loc[dynamic.CHANNELS].reset_index()
    fwd = pd.read_csv(ARCHIVE/'fwd_moduli.csv').query("lane == 'Inside' and station == 7700")
    params = fwd[['bound_scale','base_mpa','clay_mpa']].to_numpy()[0]
    mesh = dynamic.truck_mesh(refine='xz')
    training = waves[pd.to_datetime(waves.date) <= CUTOFF]
    assert set(training.date) == {'2017-11-27'}
    # Match waveform shape with a signed gain fitted per channel for each
    # candidate. Freeze those gains before evaluating later recordings.
    fit = []
    gains = {}
    for scale in SCALES:
        p = params.copy()
        p[0] *= scale
        day = '2017-11-27'
        kernel, _ = dynamic.bank(mesh, sensors, p, inventory.loc[day,'temp_c'])
        wave = training.copy()
        wave['physical'] = simulate(wave, kernel)
        gains[scale] = {}
        for sensor, group in wave.groupby('sensor'):
            obs, pred = group.measured_raw.to_numpy(), group.physical.to_numpy()
            gain = float(obs@pred/(pred@pred))
            gains[scale][sensor] = gain
            fit.append(dict(scale=scale, sensor=sensor,
                            nrmse=np.linalg.norm(gain*pred-obs)/np.linalg.norm(obs)))
        print('Calibrated stiffness factor', scale, flush=True)
    table = pd.DataFrame(fit)
    table.to_csv(HERE/'origin_calibration.csv', index=False)
    selected = {name: float(table[table.sensor.isin(channels)].groupby('scale').nrmse.mean().idxmin())
                for name, channels in GROUPS.items()}
    models = dict(baseline=1., **selected)
    held = []
    for scale in sorted(set(models.values())):
        p = params.copy()
        p[0] *= scale
        for day, samples in waves[waves.split == 'holdout'].groupby('date'):
            kernel, _ = dynamic.bank(mesh, sensors, p, inventory.loc[day,'temp_c'])
            samples = samples.assign(physical=simulate(samples, kernel))
            for (file,sensor), group in samples.groupby(['file','sensor']):
                obs = group.measured_raw.to_numpy()
                error = gains[scale][sensor]*group.physical.to_numpy()-obs
                held.append(dict(scale=scale, day=day, file=file, sensor=sensor,
                                 nrmse=np.linalg.norm(error)/np.linalg.norm(obs)))
        pd.DataFrame(held).to_csv(HERE/'origin_transient_holdout.csv', index=False)
    # Freeze the accumulation checkpoint to isolate the stiffness perturbation.
    model = json.loads((HERE/'model.json').read_text())
    actual = pd.read_csv(ARCHIVE/'profile_observations.csv').query("run == 'main'")
    rows = []
    for file in sorted(HERE.glob('inputs_*.json')):
        inputs = json.loads(file.read_text())
        day = inputs['forecast_day']
        for name, scale in models.items():
            case = json.loads(file.read_text())
            for station in case['stations']:
                station['moduli_mpa'][:2] = [scale*m for m in station['moduli_mpa'][:2]]
            for result in predict(model, case)['stations']:
                station = result['station']
                observed = actual[(actual.day == day) & (actual.station == station)].sort_values('x_m')
                np.testing.assert_allclose(observed.x_m, X)
                z = observed.actual_mm.to_numpy()
                err = np.array([result['inner_rut_mm'],result['outer_rut_mm']])-rut(z)
                rows.append(dict(model=name, scale=scale, day=day, station=station,
                    profile_mse=np.mean((np.asarray(result['profile_mm'])-z)**2),
                    rut_mse=np.mean(err**2)))
    result = pd.DataFrame(rows)
    result.to_csv(HERE/'origin_transfer.csv', index=False)
    print(result.groupby(['model','scale'])[['profile_mse','rut_mse']].mean().pow(.5))


if __name__ == '__main__':
    main()
