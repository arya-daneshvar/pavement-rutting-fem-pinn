"""Generate independent off-station stiffness combinations for offline training."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

from pathlib import Path
import sys

import numpy as np
from scipy.stats import qmc

from predict import X, register

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'mnroad_cell235_fem_20261128'))
import mechanics


def main():
    scale = qmc.LatinHypercube(d=3, seed=235).random(12)
    cases = qmc.scale(scale, [.23, 30, 95], [.48, 65, 155])
    mesh = mechanics.truck_mesh(refine='xz')
    load = mechanics.truck_load(mesh)
    mechanics.LEVELS = [5., 20., 35.]
    out = HERE/'offline_training_grid'
    out.mkdir(exist_ok=True)
    for index, parameters in enumerate(cases):
        path = out/f'case_{index:02}.npz'
        if path.exists():
            continue
        profiles, checks, _ = mechanics.kernels(mesh, load, parameters)
        if max(check['loaded_equilibrium'] for check in checks) > 1e-8:
            raise RuntimeError(f'Failed equilibrium check for {parameters}')
        data = register(np.array([np.interp(X, mechanics.X, z) for z in profiles]))
        temporary = path.with_suffix('.tmp')
        with temporary.open('wb') as stream:
            np.savez_compressed(stream, parameters=parameters, moduli_mpa=mechanics.moduli(parameters,20),
                                temperatures_c=mechanics.LEVELS, profile_mm=data)
        temporary.replace(path)
        print(index, parameters, flush=True)


if __name__ == '__main__':
    main()
