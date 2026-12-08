"""Recompute the station FEM kernels with the frozen transient correction.

This is conditional retrospective replay. The truck-test calibration extends
past the ALPS anchor, and the replay receives observed interval forcing.
"""
from argparse import Namespace
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

from train import OUT, fem
import mechanics
import replay
import numpy as np
import pandas as pd


def main():
    factors = pd.read_csv(OUT / "stiffness_factors.csv", index_col=0).iloc[:, 0]
    temperatures = pd.read_csv(fem.HERE / "final_results/pass_inventory.csv").groupby("date").temp_c.first()
    temperature = temperatures.loc[factors.index].to_numpy()
    transform = np.arctanh(np.clip(np.log(factors)/np.log(2), -0.999999, 0.999999))
    design = np.column_stack((np.ones(len(temperature)), (temperature-15)/15))
    bias, slope = np.linalg.lstsq(design, transform, rcond=None)[0]
    original = mechanics.moduli

    def corrected(params, temp):
        params = params.copy()
        bounded_temp = np.clip(temp, temperature.min(), temperature.max())
        params[0] *= np.exp(np.log(2)*np.tanh(bias + slope*(bounded_temp-15)/15))
        return original(params, temp)

    mechanics.moduli = corrected
    out = OUT / "rut_replay"
    out.mkdir(exist_ok=True)
    station_params = pd.read_csv(fem.OLD / "results/fwd_moduli.csv").query("lane=='Inside'").sort_values("station")
    mesh = mechanics.truck_mesh(refine="xz")
    load = mechanics.truck_load(mesh)
    kernels = []
    for row in station_params.itertuples():
        params = np.array([row.bound_scale, row.base_mpa, row.clay_mpa])
        response, _, _ = mechanics.kernels(mesh, load, params)
        kernels.append(response)
        print("ALPS station", row.station, flush=True)
    np.savez_compressed(out/"truck_kernels.npz", station=station_params.station.to_numpy(),
                        x_m=mechanics.X, temperatures_c=mechanics.LEVELS, elevation_mm=kernels)
    replay.main(Namespace(data=fem.DEFAULT_DATA, out=out))


if __name__ == "__main__":
    main()
