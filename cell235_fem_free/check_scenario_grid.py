"""Test independent stiffness/temperature/load combinations against fresh FEM."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

from argparse import ArgumentParser
import itertools
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd

from predict import X, register, response

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'mnroad_cell235_fem_20261128'))
import mechanics


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--model', type=Path, default=HERE/'model.json')
    cli.add_argument('--output', type=Path, default=HERE/'scenario_grid.csv')
    args = cli.parse_args()
    model = json.loads(args.model.read_text())
    cache = HERE/'offline_scenario_checks'
    cache.mkdir(exist_ok=True)
    mesh = None
    rows = []
    for (bound, base, clay), multiplier in itertools.product(
            [(0.37, 45., 130.), (0.43, 53., 125.)], [.8, 1.2]):
        parameters = np.array([bound, base, clay])
        temperatures = [11., 27.]
        mechanics.LEVELS = temperatures
        path = cache/f'{bound}_{base}_{clay}_{multiplier}.npz'
        if path.exists():
            with np.load(path) as saved:
                targets, elapsed = saved['targets'], float(saved['seconds'])
        else:
            if mesh is None:
                mesh = mechanics.truck_mesh(refine='xz')
                load = mechanics.truck_load(mesh)
            start = perf_counter()
            values, _, _ = mechanics.kernels(mesh, load*multiplier, parameters)
            elapsed = perf_counter()-start
            targets = register(np.array([np.interp(X, mechanics.X, z) for z in values]))
            temporary = path.with_suffix('.tmp')
            with temporary.open('wb') as stream:
                np.savez_compressed(stream, targets=targets, seconds=elapsed)
            temporary.replace(path)
        stiffness = mechanics.moduli(parameters, 20)
        start = perf_counter()
        estimated = multiplier*response(model, np.tile(stiffness, (2,1)), temperatures)
        runtime = perf_counter()-start
        for temperature, target, prediction in zip(temperatures, targets, estimated):
            error = prediction-target
            rows.append(dict(bound_scale=bound, base_mpa=base, clay_mpa=clay,
                             temperature_c=temperature, load_multiplier=multiplier,
                             rmse_mm=np.sqrt(np.mean(error**2)),
                             relative_l2=np.linalg.norm(error)/np.linalg.norm(target),
                             fem_pair_seconds=elapsed, surrogate_pair_seconds=runtime))
        pd.DataFrame(rows).to_csv(args.output, index=False)
        print(bound, multiplier, elapsed, flush=True)


if __name__ == '__main__':
    main()
