"""Freeze measured earlier-survey targets; never load later-survey elevations."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
P=Path(__file__).resolve().parent
SOURCE=P.parent/'fem_validation_29_AA01_CN2_201804_202212/NATIVE_LASER_POINTS.parquet'
OUT=P/'profile_calibration_inputs_001'
def main():
    OUT.mkdir(exist_ok=False)
    dates=['2018-04-23','2020-06-22','2021-05-10']
    protocol=dict(calibration_dates=dates,baseline_date=dates[0],reserved_evaluation_dates=['2022-12-07','2023-11-16','2024-04-21'],native_coordinate='outside-shoulder export offset; no recentering or lateral stretching',comparison_grid_m=dict(start=0.,end=3.05,spacing=.01),elevation_sign='native normalized elevation, positive upward; FEM downward displacement must be subtracted',interpolation='piecewise linear within measured support only',measurement_processing='input elevations already processed by LTPP; do not apply acquisition filter a second time',longitudinal_registration='exact identical recorded station coordinate across calibration visits',limitations=['Survey-specific endpoint normalization and lane-edge registration unresolved','Common-support deltas are conditional profile-change targets, not recovered physical deformation','Native full-width profiles retained; no baseline invented outside 2018 support'],measured='normalized surface profile',derived='interpolated common-support profiles and changes',assumed='station identity and native shoulder coordinate alignment across visits',missing='absolute elevation datum, acquisition XML/control edits, initial internal state',source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest())
    (OUT/'PROTOCOL_BEFORE_READ.json').write_text(json.dumps(protocol,indent=2))
    cols=['VISIT_NO','RUN_NUMBER','STATION','x_export_m','elevation_mm','START_DATE','RECORD_STATUS','PVMT_WIDTH']
    d=pd.read_parquet(SOURCE,filters=[('START_DATE','in',dates)],columns=cols)
    assert set(d.START_DATE)==set(dates) and d.RECORD_STATUS.eq('E').all()
    d.to_parquet(OUT/'EARLIER_NATIVE_PROFILES.parquet',index=False)
    x=np.linspace(0,3.05,306);arrays=[];station_sets=[];rows=[]
    for date in dates:
        profiles=[];stations=[]
        for station,g in d[d.START_DATE.eq(date)].groupby('STATION',sort=True):
            g=g.sort_values('x_export_m');xx=g.x_export_m.to_numpy();zz=g.elevation_mm.to_numpy()
            assert len(np.unique(xx))==len(xx) and np.isfinite(zz).all()
            assert xx[0]<=x[0] and xx[-1]>=x[-1]
            profiles.append(np.interp(x,xx,zz));stations.append(station)
            rows.append(dict(date=date,station_m=station,native_points=len(g),min_x_m=xx[0],max_x_m=xx[-1],left_elevation_mm=zz[0],right_elevation_mm=zz[-1]))
        station_sets.append(np.array(stations));arrays.append(np.stack(profiles))
    assert all(np.array_equal(station_sets[0],s) for s in station_sets[1:])
    z=np.stack(arrays)
    np.savez_compressed(OUT/'COMMON_SUPPORT_TARGETS.npz',dates=np.array(dates),station_m=station_sets[0],x_m=x,elevation_up_mm=z,change_from_2018_up_mm=z-z[0])
    pd.DataFrame(rows).to_csv(OUT/'NATIVE_SUPPORT_AUDIT.csv',index=False)
    verify=dict(passed=True,calibration_native_points=len(d),stations=len(station_sets[0]),dates=dates,later_elevations_loaded=False,profile_fit_calls=0,registration_physically_validated=False,artifact_sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in OUT.iterdir() if f.is_file()})
    (OUT/'VERIFICATION.json').write_text(json.dumps(verify,indent=2));print(json.dumps(verify,indent=2))
if __name__=='__main__':main()
