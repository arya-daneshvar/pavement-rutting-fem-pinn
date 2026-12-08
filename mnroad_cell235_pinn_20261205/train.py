"""Fit a temperature-dependent bound-layer stiffness correction to Cell 235."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mnroad_cell235_dynamic_20261205"))
import run as fem
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

OUT = Path(__file__).resolve().parent
OLD = fem.HERE / "final_results"
LEVELS = np.array([0.5, 0.75, 1., 1.5, 2.])


def response(mesh, sensors, params, temperature, scale):
    corrected = params.copy()
    corrected[0] *= scale
    return fem.bank(mesh, sensors, corrected, temperature)[0]


def main():
    sensors = fem.sheet(fem.DEFAULT_DATA, "Sensor Locations").set_index("SENSOR_ID").loc[fem.CHANNELS].reset_index()
    params = pd.read_csv(fem.OLD / "results/fwd_moduli.csv").query("lane=='Inside' and station==7700")
    params = params[["bound_scale", "base_mpa", "clay_mpa"]].to_numpy()[0]
    cases = pd.read_csv(OLD / "pass_inventory.csv").groupby("date").temp_c.first()
    wave = pd.read_csv(OLD / "waveforms.csv.gz")
    wave = wave[wave.date.isin(cases[cases.index.isin(wave.date)].index)].reset_index(drop=True)
    reference = np.load(OLD / "sensor_kernels.npz")
    cases = cases.loc[sorted(wave.date.unique())]
    pilot_temp = cases.loc["2019-04-26"]
    checks = []
    previous = reference["2019-04-26"]
    for refinement in ("xz2", True):
        mesh = fem.truck_mesh(refine=refinement, extent=12)
        current = response(mesh, sensors, params, pilot_temp, 1.)
        delta = np.linalg.norm(current - previous, axis=(1, 2)) / np.linalg.norm(previous, axis=(1, 2))
        checks.extend(dict(mesh=str(refinement), elements=mesh.nel, sensor=c, relative_change=d)
                      for c, d in zip(fem.CHANNELS, delta))
        print(refinement, mesh.nel, delta, flush=True)
    pd.DataFrame(checks).to_csv(OUT / "mesh_checks.csv", index=False)
    fit = wave.split.eq("calibration").to_numpy()
    obs = wave.measured_raw.to_numpy()
    gains = wave.sensor.map(pd.read_csv(OLD / "channel_gains.csv", index_col=0).iloc[:, 0]).to_numpy()
    groups = list(wave.groupby(["date", "sensor"]).groups.items())
    norm = wave.groupby(["file", "sensor"]).measured_raw.transform(lambda x: np.sqrt(np.mean(x*x))).to_numpy()
    norm = np.maximum(norm, 1e-12)

    def decode(day, kernel, dest):
        for (date, channel), indices in groups:
            if date != day:
                continue
            distance = wave.distance_m.to_numpy()[indices]
            traces = kernel[fem.CHANNELS.index(channel)]
            dest[indices] = sum(np.interp(distance - axle, fem.GRID, trace, left=0, right=0)
                                for axle, trace in zip(fem.AXLES, traces))

    bank = np.zeros((len(LEVELS), len(wave)))
    for k, scale in enumerate(LEVELS):
        for day in cases.index.intersection(sorted(fem.FIT)):
            decode(day, response(mesh, sensors, params, cases[day], scale), bank[k])
        print("training stiffness factor", scale, flush=True)

    def factor(temp, weights):
        return np.exp(np.log(2) * np.tanh(weights[0] + weights[1] * (temp - 15) / 15))

    def predict(weights, exact=False):
        result = np.zeros(len(wave))
        for day, temp in cases.items():
            scale = factor(temp, weights)
            if exact:
                decode(day, response(mesh, sensors, params, temp, scale), result)
            else:
                hi = np.searchsorted(LEVELS, scale, side="right").clip(1, len(LEVELS)-1)
                fraction = (scale - LEVELS[hi-1]) / (LEVELS[hi] - LEVELS[hi-1])
                mask = day_masks[day]
                result[mask] = (1-fraction)*bank[hi-1, mask] + fraction*bank[hi, mask]
        return result * gains

    day_masks = {day: wave.date.eq(day).to_numpy() for day in cases.index}
    weights = least_squares(lambda w: np.r_[((predict(w)-obs)/norm)[fit][::4] / np.sqrt(fit.sum()/4),
                                             0.05*w], [0., 0.]).x
    wave["corrected"] = predict(weights, exact=True)
    wave["refined_fem"] = predict(np.zeros(2), exact=True)
    for name in ("corrected", "refined_fem", "predicted_raw"):
        wave[name + "_sqerr"] = ((wave[name] - obs) / norm)**2
    scores = wave.groupby(["date", "split", "file", "sensor"])[
        ["corrected_sqerr", "refined_fem_sqerr", "predicted_raw_sqerr"]].mean().pow(0.5)
    scores.to_csv(OUT / "pass_nrmse.csv")
    pd.Series({day: factor(temp, weights) for day, temp in cases.items()}).to_csv(OUT / "stiffness_factors.csv")
    print(scores.groupby(["split", "sensor"]).median(), flush=True)


if __name__ == "__main__":
    main()
