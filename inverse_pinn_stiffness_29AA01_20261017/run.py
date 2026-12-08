"""Frozen staged experiment; no field inversion before numerical qualification."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
from pathlib import Path
import argparse, hashlib, json, platform, time
import numpy as np
import pandas as pd
from fem import Model,compare,patch_test,BOUNDS

P=Path(__file__).resolve().parent;ROOT=P.parent;A=ROOT/'fem_validation_29_AA01_CN2_201804_202212'
def save(name,obj):
    (P/name).write_text(json.dumps(obj,indent=2,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item() if isinstance(x,np.generic) else str(x))+'\n')
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def lab_material(temperature,freq=10):
    d=pd.read_csv(A/'ASPHALT_DYNAMIC_TESTS_LINKED.csv');d=d[(d.FIELD_SET==1)&(d.RECORD_STATUS=='E')]
    vals={};records=[]
    for layer in [7,6,4,3]:
        i=7-layer;T=float(temperature[i]);specimens=[]
        for sid,g in d[d.LAYER_NO==layer].groupby('TST_ID'):
            at=[]
            for f,h in g.groupby('TEST_FREQUENCY'):
                h=h.sort_values('TEST_TEMPERATURE')
                if not h.TEST_TEMPERATURE.min()<=T<=h.TEST_TEMPERATURE.max():raise ValueError('Temperature outside lab support')
                at.append([f,np.interp(T,h.TEST_TEMPERATURE,np.log(h.storage_MPa))])
            at=np.array(sorted(at));value=float(np.exp(np.interp(np.log(freq),np.log(at[:,0]),at[:,1])))
            specimens.append(value);records.append(dict(layer=layer,TST_ID=int(sid),temperature_C=T,frequency_Hz=freq,storage_MPa=value))
        vals[layer]=float(np.exp(np.mean(np.log(specimens))))
    vals[5]=np.sqrt(vals[6]*vals[4]);vals[2]=100.;vals[1]=80.
    return np.array([vals[k] for k in [7,6,5,4,3,2,1]]),records

def prepare():
    # The parquet contains historical evaluation rows; only calibration dates enter this stage.
    full=pd.read_parquet(A/'FWD_PREPARED_DROPS.parquet');d=full[full.TEST_DATE.isin(['2018-04-24','2020-06-23'])].copy()
    d=d[(d.LANE_NO=='F1')&(d.DROP_HEIGHT==2)&(d.RECORD_STATUS=='E')&(d.metadata_status=='E')&d.metadata_eligible&d.NON_DECREASING_DEFL.isna()]
    stations=sorted(d.POINT_LOC.unique());train=stations[::2];test=stations[1::2]
    d['split']=np.where(d.POINT_LOC.isin(train),'calibration','spatial_evaluation')
    d.to_csv(P/'CALIBRATION_DATE_SELECTION.csv',index=False)
    sensors=pd.read_csv(A/'extracts/FWD_INDIRECT/MON_DEFL_DEV_SENSORS.csv');temp=pd.read_csv(A/'extracts/FWD/MON_DEFL_TEMP_VALUES.csv');depth=pd.read_csv(A/'extracts/FWD/MON_DEFL_TEMP_DEPTHS.csv')
    basins=[];materials={};lab=[];repeat=[];temps=[];material_failures=[]
    for date,g in d.groupby('TEST_DATE'):
        cfgs=g.CONFIGURATION_NO.unique();rad=[]
        for cfg in cfgs:
            s=sensors[(sensors.CONFIGURATION_NO==cfg)&(sensors.RECORD_STATUS=='E')].sort_values('SENSOR_NO')
            assert s.SENSOR_NO.tolist()==list(range(1,10));rad.append(s.CENTER_OFFSET.to_numpy()/1000)
        assert all(np.array_equal(rad[0],r) for r in rad)
        tt=temp[(temp.TEST_DATE==date)&(temp.RECORD_STATUS=='E')]
        dd=depth[(depth.TEST_DATE==date)&(depth.RECORD_STATUS=='E')]
        assert len(dd)==1 and len(tt)>0
        z=np.array([dd.iloc[0][f'LAYER_TEMP_DEPTH_{k}']/1000 for k in range(1,5)])
        tv=np.array([tt[f'LAYER_TEMPERATURE_{k}'].median() for k in range(1,5)])
        ts=np.interp((BOUNDS[:-1]+BOUNDS[1:])/2,z,tv)
        try:
            E,rec=lab_material(ts);materials[date]=E;lab.extend([dict(date=date,**r) for r in rec])
        except ValueError as exc:
            material_failures.append(dict(date=date,error=str(exc),disposition='No extrapolation; no status-C promotion; field qualification fails for this date'))
        temps.append(dict(date=date,probe_depth_m=z.tolist(),median_temperature_C=tv.tolist(),layer_mid_temperature_C=ts.tolist(),endpoint_continuation_assumed=True))
        for (station,split),h in g.groupby(['POINT_LOC','split']):
            y=np.stack([h[f'PEAK_DEFL_{i}'].to_numpy()*600/h.DROP_LOAD.to_numpy() for i in range(1,10)],axis=1)
            mean=y.mean(0)
            for j,r in enumerate(rad[0]):
                basins.append(dict(date=date,station_m=station,split=split,sensor=j+1,signed_offset_m=r,radius_m=abs(r),mean_um=mean[j],repeat_sd_um=float(y[:,j].std(ddof=1)),repeat_n=len(h)))
            if split=='calibration':
                for v in y-mean:repeat.append(dict(date=date,station_m=station,residual_um=v.tolist()))
    pd.DataFrame(basins).to_csv(P/'SELECTED_BASINS.csv',index=False);pd.DataFrame(lab).to_csv(P/'LAB_INTERPOLATION.csv',index=False)
    save('MATERIALS.json',materials);save('TEMPERATURE_MAPPING.json',temps);save('EMPIRICAL_REPEAT_RESIDUALS.json',repeat)
    save('MATERIAL_QUALIFICATION.json',dict(pass_all_calibration_dates=not material_failures,failures=material_failures,record_status_rule='E only; C rows retain incomplete QC status',source='https://www.fhwa.dot.gov/publications/research/infrastructure/pavements/ltpp/15049/010.cfm'))
    save('DATA_SPLIT.json',dict(calibration_stations_m=train,spatial_evaluation_stations_m=test,calibration_drop_count=int((d.split=='calibration').sum()),spatial_drop_count=int((d.split!='calibration').sum()),evaluation_date_not_used_for_selection='2022-11-14',temperature_limit='Episodic section probe, not spatially measured temperature at every layer/station',lab_status='Retrospective interpolation, not a qualified complete viscoelastic law'))
    return materials

def numerical():
    started=time.monotonic();patch=patch_test();save('ELEMENT_CHECKS.json',patch)
    assert patch['pass']
    materials=prepare();E=materials['2018-04-24'];rows=[];cases=[];models={};sols={}
    # No 2022 observations are used for numerical or material choices.
    plan=[(0,32.),(1,32.),(2,32.),(2,16.),(2,64.)]
    for level,extent in plan:
        tag=f'L{level}_D{int(extent)}';t=time.monotonic();m=Model(level,extent);s=m.solve(E)
        case=dict(case=tag,level=level,extent_m=extent,DOF=m.nd,elements=len(m.e),seconds=time.monotonic()-t,center_um=m.surface(s,[0])[0],**s['checks'])
        cases.append(case);models[tag]=m;sols[tag]=s
        print(json.dumps(case),flush=True)
        save('NUMERICAL_CASES.json',cases)
    for a,b,kind in [('L0_D32','L1_D32','mesh_coarse_medium'),('L1_D32','L2_D32','mesh_medium_fine'),('L2_D16','L2_D32','domain_16_32'),('L2_D32','L2_D64','domain_32_64')]:
        for row in compare(models[a],sols[a],models[b],sols[b]):rows.append(dict(comparison=kind,coarser=a,finer=b,**row))
    # Homogeneous circular-load half-space analytical check: the same geometry.
    m=Model(1,64.,homogeneous=True);s=m.solve(np.full(7,100.));exact=2*600e3*.15*(1-.35**2)/100e6*1e6
    homogeneous=dict(center_um=float(m.surface(s,[0])[0]),analytical_um=exact,relative_error=float(abs(m.surface(s,[0])[0]-exact)/exact),**s['checks'])
    save('HOMOGENEOUS_CHECK.json',homogeneous)
    table=pd.DataFrame(rows);table['pass_2pct']=table.relative_L2<=.02;table.to_csv(P/'CONVERGENCE.csv',index=False)
    required=table[table.comparison.isin(['mesh_medium_fine','domain_32_64'])]
    checks=all(max(c[k] for k in ['free_equilibrium','vertical_reaction','energy','external_work','load_relative'])<1e-8 for c in cases)
    passed=bool(required.pass_2pct.all() and checks and homogeneous['relative_error']<=.02)
    out=dict(pass_gate=passed,seconds=time.monotonic()-started,reference_case='L2_D64',required_worst=required.loc[required.relative_L2.idxmax()].to_dict(),all_equilibrium_energy_load_pass=checks,homogeneous_pass=homogeneous['relative_error']<=.02,failed_required_rows=required[~required.pass_2pct].to_dict('records'))
    save('NUMERICAL_DECISION.json',out)
    np.savez_compressed(P/'REFERENCE_FIELDS.npz',nodes=models['L2_D64'].nodes,elements=models['L2_D64'].e,layer=models['L2_D64'].layer,u=sols['L2_D64']['u'],strain=sols['L2_D64']['strain'],stress=sols['L2_D64']['stress'],E_MPa=E)
    print(json.dumps(out,indent=2),flush=True)
    return out

def initialize():
    files=[P/'PROTOCOL.json',P/'fem.py',P/'run.py',A/'FWD_PREPARED_DROPS.parquet',A/'ASPHALT_DYNAMIC_TESTS_LINKED.csv',A/'LAYER_GEOMETRY.csv',A/'extracts/FWD_INDIRECT/MON_DEFL_DEV_SENSORS.csv',A/'extracts/FWD/MON_DEFL_TEMP_VALUES.csv',A/'extracts/FWD/MON_DEFL_TEMP_DEPTHS.csv',ROOT/'02 - First test/src/fem/axisymmetric.py']
    manifest={str(p.relative_to(ROOT)):dict(sha256=sha(p),bytes=p.stat().st_size) for p in files}
    previous=P/'INPUT_MANIFEST.json'
    if previous.exists():
        old=json.loads(previous.read_text())
        if old!=manifest:raise RuntimeError('Input seal mismatch; preserve this attempt and use an explicit successor')
    else:save('INPUT_MANIFEST.json',manifest)
    save('ENVIRONMENT.json',dict(python=platform.python_version(),platform=platform.platform(),numpy=np.__version__,scipy=__import__('scipy').__version__,pandas=pd.__version__))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['numerical'],default='numerical');args=parser.parse_args()
    initialize();numerical()
