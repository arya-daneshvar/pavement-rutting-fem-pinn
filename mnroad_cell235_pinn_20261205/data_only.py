"""Independent distance, temperature and speed regression benchmark."""
from train import fem, OLD, OUT
import numpy as np
import pandas as pd


def main():
    wave = pd.read_csv(OLD / "waveforms.csv.gz")
    obs = wave.measured_raw.to_numpy()
    fit = wave.split.eq("calibration").to_numpy()
    norm = wave.groupby(["file", "sensor"]).measured_raw.transform(lambda x: np.sqrt(np.mean(x*x))).to_numpy()
    norm = np.maximum(norm, 1e-12)
    cases = pd.read_csv(OLD / "pass_inventory.csv").groupby("date").temp_c.first()
    from sklearn.linear_model import Ridge
    speeds = pd.read_csv(OLD / "pass_inventory.csv").set_index("file").speed_kmh
    temperatures = wave.date.map(cases).to_numpy()
    speed = wave.file.map(speeds).to_numpy()
    wave["data_only"] = 0.
    for channel, indices in wave.groupby("sensor").groups.items():
        local_fit = fit[indices]
        distance = wave.distance_m.to_numpy()[indices]
        centers = np.arange(-1.5, fem.AXLES[-1]+1.6, 0.25)
        basis = np.exp(-0.5*((distance[:, None] - centers)/0.22)**2)
        features = np.concatenate([basis, basis*(temperatures[indices, None]-15)/15,
                                   basis*(speed[indices, None]-40)/40], axis=1)
        model = Ridge(alpha=10., fit_intercept=False)
        model.fit(features[local_fit], obs[indices][local_fit],
                  sample_weight=1/norm[indices][local_fit]**2)
        wave.loc[indices, "data_only"] = model.predict(features)
    wave["data_only_sqerr"] = ((wave.data_only - obs) / norm)**2
    scores = wave.groupby(["date", "split", "file", "sensor"]).data_only_sqerr.mean().pow(0.5)
    scores.to_csv(OUT / "data_only_nrmse.csv")
    print(scores.groupby(["split", "sensor"]).median())


if __name__ == "__main__":
    main()
