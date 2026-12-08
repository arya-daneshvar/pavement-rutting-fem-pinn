"""Cross gauge length with depth at the archived April 2020 temperature."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DYNAMIC = HERE.parent/'mnroad_cell235_dynamic_20261205'
sys.path.insert(0, str(DYNAMIC))
from run import CHANNELS, DEFAULT_DATA, OLD, bank, sheet, truck_mesh

def main():
    directory = DYNAMIC/'final_results'
    date = '2020-04-29'
    temp = pd.read_csv(directory/'pass_inventory.csv').query('date == @date').temp_c.iloc[0]
    moduli = pd.read_csv(OLD/'results/fwd_moduli.csv').query("lane == 'Inside' and station == 7700")
    p = moduli[['bound_scale','base_mpa','clay_mpa']].to_numpy()[0]
    sensors = sheet(DEFAULT_DATA, 'Sensor Locations').set_index('SENSOR_ID').loc[CHANNELS].reset_index()
    with np.load(directory/'sensor_kernels.npz') as data:
        ref = data[date]
    mesh = truck_mesh(refine='xz')
    rows = []
    for depth in (.1016, .139):
        sensors.loc[:3,'SENSOR_DEPTH_IN'] = depth/.0254
        for length in (.05, .10, .20):
            traces, _ = bank(mesh, sensors, p, temp, gauge_length_m=length)
            for name, a, b in zip(CHANNELS[:4], traces[:4], ref[:4]):
                rows.append(dict(depth_m=depth, length_m=length, sensor=name,
                    relative_change=np.linalg.norm(a-b)/np.linalg.norm(b),
                    peak_ratio=np.max(abs(a))/np.max(abs(b))))
    pd.DataFrame(rows).to_csv(HERE/'gauge_sensitivity.csv', index=False)

if __name__ == '__main__':
    main()
