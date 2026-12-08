"""Rebuild permitted FWD training/spatial labels and laboratory support."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
BASE=ROOT/'fem_validation_29_AA01_CN2_201804_202212'

def main():
    out=HERE/'fwd_inputs_001';out.mkdir(exist_ok=False)
    source=BASE/'FWD_PREPARED_DROPS.parquet'
    drops=pd.read_parquet(source,filters=[('TEST_DATE','==','2018-04-24')])
    drops=drops[(drops.LANE_NO=='F1')&(drops.DROP_HEIGHT==2)&(drops.RECORD_STATUS=='E')&(drops.metadata_status=='E')&drops.metadata_eligible&drops.NON_DECREASING_DEFL.isna()].copy()
    assert drops.CONSTRUCTION_NO.eq(2).all() and drops.PLATE_RADIUS.eq(150).all() and drops.DROP_LOAD.gt(0).all()
    sensors=pd.read_csv(BASE/'extracts/FWD_INDIRECT/MON_DEFL_DEV_SENSORS.csv')
    configs=[]
    for cfg in drops.CONFIGURATION_NO.unique():
        g=sensors[(sensors.CONFIGURATION_NO==cfg)&sensors.RECORD_STATUS.eq('E')].sort_values('SENSOR_NO')
        assert g.SENSOR_NO.tolist()==list(range(1,10))
        configs.append(g.CENTER_OFFSET.to_numpy(float)/1000)
    assert all(np.array_equal(configs[0],r) for r in configs)
    stations=sorted(drops.POINT_LOC.unique());train=stations[::2];test=stations[1::2]
    drops['split']=np.where(drops.POINT_LOC.isin(train),'calibration','spatial_evaluation')
    rows=[];repeat=[]
    for (station,split),g in drops.groupby(['POINT_LOC','split']):
        values=np.column_stack([g[f'PEAK_DEFL_{k}'].to_numpy(float)*600/g.DROP_LOAD for k in range(1,10)])
        mean=values.mean(axis=0)
        for k,r in enumerate(configs[0]):rows.append(dict(date='2018-04-24',station_m=float(station),split=split,sensor=k+1,signed_offset_m=float(r),radius_m=float(abs(r)),mean_um=float(mean[k]),repeat_sd_um=float(values[:,k].std(ddof=1)),repeat_n=len(g)))
        if split=='calibration':
            for d in values-mean:repeat.append(dict(station_m=float(station),residual_um=d.tolist()))
    labels=pd.DataFrame(rows);labels.to_csv(out/'BASINS.csv',index=False)
    drops.to_csv(out/'SELECTED_DROPS.csv',index=False)
    archived=pd.read_csv(ROOT/'inverse_pinn_stiffness_29AA01_20261017/SELECTED_BASINS.csv')
    archived=archived[archived.date.eq('2018-04-24')].reset_index(drop=True)
    assert np.allclose(labels.mean_um,archived.mean_um,rtol=0,atol=1e-12)
    lab=pd.read_csv(BASE/'ASPHALT_DYNAMIC_TESTS_LINKED.csv')
    lab=lab[(lab.FIELD_SET==1)&lab[['RECORD_STATUS','RECORD_STATUS_link','RECORD_STATUS_master']].eq('E').all(axis=1)]
    temps=json.loads((ROOT/'inverse_pinn_stiffness_29AA01_20261017/TEMPERATURE_MAPPING.json').read_text())
    support=[];materials={}
    for item in temps:
        date=item['date'];vals={};records=[];fail=[]
        for layer in [7,6,4,3]:
            T=item['layer_mid_temperature_C'][7-layer];specimens=[]
            # 10 Hz only; neither a neighboring frequency nor a fitted
            # extrapolation may stand in for missing measured support.
            for sid,g in lab[(lab.LAYER_NO==layer)&lab.TEST_FREQUENCY.eq(10)].groupby('TST_ID'):
                g=g.sort_values('TEST_TEMPERATURE');supported=g.TEST_TEMPERATURE.min()<=T<=g.TEST_TEMPERATURE.max()
                support.append(dict(date=date,layer=layer,TST_ID=int(sid),frequency_Hz=10.,target_temperature_C=T,min_measured_C=g.TEST_TEMPERATURE.min(),max_measured_C=g.TEST_TEMPERATURE.max(),supported=bool(supported)))
                if supported:specimens.append(float(np.exp(np.interp(T,g.TEST_TEMPERATURE,np.log(g.storage_MPa)))))
                else:fail.append(dict(layer=layer,TST_ID=int(sid)))
            if specimens:vals[layer]=float(np.exp(np.mean(np.log(specimens))))
            else:fail.append(dict(layer=layer,reason='no supported specimens'))
        if not fail:
            vals[5]=float(np.sqrt(vals[6]*vals[4]));vals[2]=100.;vals[1]=80.
            materials[date]=[vals[k] for k in [7,6,5,4,3,2,1]]
    pd.DataFrame(support).to_csv(out/'TEMPERATURE_SUPPORT.csv',index=False)
    original=json.loads((ROOT/'inverse_pinn_stiffness_29AA01_20261017/MATERIALS.json').read_text())
    assert np.allclose(materials['2018-04-24'],original['2018-04-24'],rtol=1e-12)
    assert '2020-06-23' not in materials
    (out/'MATERIALS.json').write_text(json.dumps(materials,indent=2))
    (out/'TRAINING_REPEAT_RESIDUALS.json').write_text(json.dumps(repeat,indent=2))
    paths=[source,BASE/'ASPHALT_DYNAMIC_TESTS_LINKED.csv',BASE/'extracts/FWD_INDIRECT/MON_DEFL_DEV_SENSORS.csv',ROOT/'inverse_pinn_stiffness_29AA01_20261017/TEMPERATURE_MAPPING.json',Path(__file__)]
    verification=dict(selected_drops=len(drops),calibration_stations=len(train),spatial_evaluation_stations=len(test),sensors=9,archived_basins_reproduced=True,lab_moduli_reproduced=True,all_used_records_status_E=True,calibration_dates=['2018-04-24'],no_2022_drop_values_loaded=True,no_profile_elevations_loaded=True,material_2020_unsupported=True,layer5_assumed=True,material_test_dates_retrospective=True,source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    (out/'VERIFICATION.json').write_text(json.dumps(verification,indent=2));print(json.dumps(verification,indent=2))

if __name__=='__main__':main()
