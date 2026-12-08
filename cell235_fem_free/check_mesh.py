"""Cross-check permanent response under simultaneous longitudinal refinement."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

from pathlib import Path
import sys

import numpy as np
import pandas as pd

from predict import X, register

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent/'mnroad_cell235_fem_20261128'
sys.path.insert(0, str(PROJECT))
import mechanics


def main():
    archive = PROJECT/'results'
    station = 7800
    fwd = pd.read_csv(archive/'fwd_moduli.csv').query("lane == 'Inside' and station == @station")
    params = fwd[['bound_scale','base_mpa','clay_mpa']].to_numpy()[0]
    with np.load(archive/'truck_kernels.npz') as data:
        index = list(data['station']).index(station)
        baseline = register(np.array([np.interp(X,data['x_m'],z) for z in data['elevation_mm'][index]]))
    mesh = mechanics.truck_mesh(refine=True)
    values, checks, _ = mechanics.kernels(mesh, mechanics.truck_load(mesh), params)
    output = register(np.array([np.interp(X, mechanics.X, z) for z in values]))
    errors = np.linalg.norm(output-baseline, axis=1)/np.linalg.norm(output, axis=1)
    result = pd.DataFrame(checks)
    result['relative_l2'] = errors
    result['station'] = station
    result['elements'] = mesh.nel
    result.to_csv(HERE/'longitudinal_mesh_check.csv', index=False)
    print(result.to_string(index=False))


if __name__ == '__main__':
    main()
