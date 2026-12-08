"""Constrain effective Vermont stiffnesses with pre-origin surface FWD bowls."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(ROOT/'mnroad_cell235_fem_20261128'))
import mechanics as fem


def main():
    source = ROOT/'fem_validation_20261013'
    basins = pd.read_csv(source/'FWD_REPEATED_DROP_BASINS.csv')
    fit = ['1994-05-25','1994-06-22','1994-08-17','1994-10-19']
    held = ['1994-09-21','1995-04-13']
    subset = basins[(basins.LANE_NO=='F1') & basins.TEST_DATE.isin(fit+held)
                    & basins.load_mean_N.between(32000,49000)]
    sensors = pd.read_csv(source/'extracts/INDIRECT/MON_DEFL_DEV_SENSORS.csv')
    config = pd.read_csv(source/'extracts/INDIRECT/MON_DEFL_DEV_CONFIG.csv').set_index('CONFIGURATION_NO')
    configurations = sorted(subset.CONFIGURATION_NO.unique())
    radii = [sensors[sensors.CONFIGURATION_NO==cid].sort_values('SENSOR_NO').CENTER_OFFSET.to_numpy()/1000
             for cid in configurations]
    assert all(np.array_equal(radii[0],x) for x in radii)
    assert (config.loc[configurations,'PLATE_RADIUS']==150).all()
    fem.FWD_RADII = radii[0]
    fem.THICKNESS = np.array([.0762,.1397,.65532])
    plate = fem.Axisymmetric(.150)
    lab = pd.read_csv(source/'ASPHALT_MR_WITH_UNITS.csv').groupby(['LAYER_NO','TEST_TEMPERATURE']).total_MPa.median()
    grid = np.array([5.,25.,40.])
    curves = np.asarray([lab.loc[i].reindex(grid).to_numpy() for i in [4,3]])
    def asphalt(temperature):
        return np.exp([np.interp(temperature,grid,np.log(c)) for c in curves])
    peak = [f'PEAK_DEFL_{i}' for i in range(1,len(fem.FWD_RADII)+1)]
    reference_load = 600e3*np.pi*.15**2
    data = {}
    for date,group in subset.groupby('TEST_DATE'):
        normalized = group[peak].multiply(reference_load/group.load_mean_N,axis=0)
        data[date] = (group.surface_temp_C.median(),normalized.median().to_numpy(),len(group))
    assert set(data)==set(fit+held)
    def forward(date,p):
        temperature,_,_ = data[date]
        return plate.solve(np.r_[p[0]*asphalt(temperature),p[1:]])
    def residual(logp):
        p = np.exp(logp)
        return np.concatenate([np.log(forward(date,p)/data[date][1]) for date in fit])
    fit_result = least_squares(residual,np.log([1.,100.,70.]),
                              bounds=(np.log([.2,25.,20.]),np.log([5.,450.,300.])),max_nfev=35)
    p = np.exp(fit_result.x)
    rows = []
    for date,(temperature,actual,n) in data.items():
        prediction = forward(date,p)
        rows.extend(dict(date=date,role='fit' if date in fit else 'held out',surf_temp_c=temperature,n_basins=n,
                         offset_m=offset,observed_um=obs,predicted_um=pred)
                    for offset,obs,pred in zip(fem.FWD_RADII,actual,prediction))
    pd.DataFrame(rows).to_csv(HERE/'fwd_bowls.csv',index=False)
    metadata = dict(fit_dates=fit,heldout_dates=held,ac_multiplier=float(p[0]),base_mpa=float(p[1]),
                    subgrade_mpa=float(p[2]),temperature_c=grid.tolist(),
                    asphalt_curves_mpa=(curves*p[0]).tolist(),moduli_mpa=np.r_[asphalt(20)*p[0],p[1:]].tolist())
    (HERE/'fwd_moduli.json').write_text(json.dumps(metadata,indent=2))
    print(metadata)


if __name__ == '__main__':
    main()
