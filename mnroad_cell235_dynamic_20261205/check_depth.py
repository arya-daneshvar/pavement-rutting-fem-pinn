"""Sensitivity to the conflicting strain gauge depth descriptions."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
import pandas as pd
from run import HERE, OLD, DEFAULT_DATA, CHANNELS, sheet, truck_mesh, bank

cli = ArgumentParser(description=__doc__)
cli.add_argument("--data", type=Path, default=DEFAULT_DATA)
args = cli.parse_args()
out = HERE/"final_results"
inventory = pd.read_csv(out/"pass_inventory.csv")
day = "2020-04-29"
temp = inventory.loc[inventory.date==day,"temp_c"].iloc[0]
p = pd.read_csv(OLD/"results/fwd_moduli.csv").query("lane=='Inside' and station==7700")
p = p[["bound_scale","base_mpa","clay_mpa"]].to_numpy()[0]
sensors = sheet(args.data, "Sensor Locations").set_index("SENSOR_ID").loc[CHANNELS].reset_index()
mesh = truck_mesh(refine="xz")
sensors.loc[:3,"SENSOR_DEPTH_IN"] = (.140-.001)/.0254
alternative,_ = bank(mesh,sensors,p,temp)
with np.load(out/"sensor_kernels.npz") as result:
    baseline = result[day]
amax = np.max(abs(alternative),axis=(1,2))
bmax = np.max(abs(baseline),axis=(1,2))
pd.DataFrame(dict(sensor=CHANNELS,peak_4in_model=bmax,peak_139mm_strain_gauge_model=amax,
                  peak_ratio=amax/bmax)).to_csv(out/"gauge_depth_sensitivity.csv",index=False)
