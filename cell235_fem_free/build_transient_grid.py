"""Generate independent temperature scenarios for the transient surrogate."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'mnroad_cell235_dynamic_20261205'))
import run as dynamic


def main():
    directory = HERE/'offline_transient_grid'
    directory.mkdir(exist_ok=True)
    sensors = dynamic.sheet(dynamic.DEFAULT_DATA, 'Sensor Locations').set_index('SENSOR_ID').loc[dynamic.CHANNELS].reset_index()
    fwd = pd.read_csv(dynamic.OLD/'results/fwd_moduli.csv').query("lane == 'Inside' and station == 7700")
    parameters = fwd[['bound_scale','base_mpa','clay_mpa']].to_numpy()[0]
    mesh = dynamic.truck_mesh(refine='xz')
    for temperature in (4., 12., 22., 28., 39.):
        file = directory/f'{temperature:g}.npz'
        if file.exists():
            continue
        profiles, checks = dynamic.bank(mesh, sensors, parameters, temperature)
        if max(check['equilibrium'] for check in checks) > 1e-8:
            raise RuntimeError(f'Failed equilibrium check at {temperature} C')
        with file.with_suffix('.tmp').open('wb') as stream:
            np.savez_compressed(stream, temperature_c=temperature, kernels=profiles)
        file.with_suffix('.tmp').replace(file)
        print(temperature, flush=True)


if __name__ == '__main__':
    main()
