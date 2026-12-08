"""Verify the corrected stiffness response with direct FEM on all stations."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from predict import TEMPERATURES, X, register, response, predict, rut
from train import ARCHIVE

HERE = Path(__file__).resolve().parent
import mechanics


def main():
    table = pd.read_csv(HERE/'origin_calibration.csv')
    pressure = table[table.sensor == '235PG002'].set_index('scale').nrmse.idxmin()
    strain = table[table.sensor.str.contains('LE|TE')].groupby('scale').nrmse.mean().idxmin()
    model = json.loads((HERE/'model.json').read_text())
    actual = pd.read_csv(ARCHIVE/'profile_observations.csv').query("run == 'main'")
    fwd = pd.read_csv(ARCHIVE/'fwd_moduli.csv').query("lane == 'Inside'")
    mesh = mechanics.truck_mesh(refine='xz')
    load = mechanics.truck_load(mesh)
    kernel_errors, field = [], []
    for scale in sorted({pressure, strain}):
        for row in fwd.itertuples():
            params = np.array([scale*row.bound_scale, row.base_mpa, row.clay_mpa])
            values, _, _ = mechanics.kernels(mesh, load, params)
            targets = register(np.array([np.interp(X, mechanics.X, z) for z in values]))
            stiffness = mechanics.moduli(params, 20)
            prediction = response(model, np.tile(stiffness, (3,1)), TEMPERATURES)
            relative = np.linalg.norm(prediction-targets, axis=1)/np.linalg.norm(targets, axis=1)
            kernel_errors.extend(dict(scale=scale, station=row.station, temperature_c=t, relative_l2=e)
                                 for t,e in zip(TEMPERATURES,relative))
            for path in sorted(HERE.glob('inputs_*.json')):
                case = json.loads(path.read_text())
                station = next(item for item in case['stations'] if item['station']==row.station)
                observed = actual[(actual.day == case['forecast_day']) &
                                  (actual.station == row.station)].sort_values('x_m')
                np.testing.assert_allclose(observed.x_m, X)
                # Reuse the production rate and integration path, replacing
                # only the neural response with the independent FEM solution.
                import predict as inference
                case['stations'] = [station]
                old_response = inference.response
                try:
                    inference.response = lambda *_: targets
                    result = predict(model, case)['stations'][0]
                finally:
                    inference.response = old_response
                z = observed.actual_mm.to_numpy()
                err = np.array([result['inner_rut_mm'],result['outer_rut_mm']])-rut(z)
                field.append(dict(scale=scale, station=row.station, day=case['forecast_day'],
                                  profile_mse=np.mean((np.asarray(result['profile_mm'])-z)**2),
                                  rut_mse=np.mean(err**2)))
            pd.DataFrame(kernel_errors).to_csv(HERE/'transfer_fem_kernel_errors.csv', index=False)
            pd.DataFrame(field).to_csv(HERE/'transfer_fem_field.csv', index=False)
            print(scale, row.station, flush=True)


if __name__ == '__main__':
    main()
