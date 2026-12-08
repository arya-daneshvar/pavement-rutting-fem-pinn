"""Build validation evidence and explicit parameter-replacement contracts."""
from pathlib import Path
import pandas as pd,numpy as np,json,hashlib,subprocess
P=Path(__file__).resolve().parent;R=P.parent
def read(name):return pd.read_csv(P/'extracts'/f'{name}.csv',low_memory=False)
def save(name,value):(P/name).write_text(json.dumps(value,indent=2,default=str)+'\n')
def dates(series):return pd.to_datetime(series,format='mixed',errors='coerce')
def layer(depth):
    return np.select([depth<.0762,depth<.2159,depth<.87122],[4,3,2],default=1)
def main():
    inv=pd.read_csv(P/'TABLE_INVENTORY.csv');assert not (inv.status=='ERROR').any()
    evidence=[]
    for f in sorted((P/'extracts').rglob('*.csv')):
        d=pd.read_csv(f,low_memory=False);dt={}
        for c in d:
            if 'DATE' in c and c not in ['DATE_SOURCE','UPDATE_LNDIR']:
                parsed=dates(d[c]);valid=parsed.dropna()
                if len(valid):dt[c]=dict(start=valid.min().isoformat(),end=valid.max().isoformat(),invalid_nonblank=int((d[c].notna()&parsed.isna()).sum()),model_window_rows=int(parsed.between('1994-05-25','1996-10-17').sum()))
        cn=d.get('CONSTRUCTION_NO',pd.Series(dtype=float))
        evidence.append(dict(path=str(f.relative_to(R)),rows=len(d),exact_duplicate_rows=int(d.duplicated().sum()),cn_values=sorted(cn.dropna().unique().tolist()),record_status_counts=d.RECORD_STATUS.value_counts(dropna=False).to_dict() if 'RECORD_STATUS' in d else {},date_coverage=dt,nonempty_fields={c:int(d[c].notna().sum()) for c in d},sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
    save('EXTRACT_EVIDENCE.json',evidence)
    dictionary=pd.read_csv(P/'schemas/INFOPAVE_LTPPDD.csv',dtype=str)
    needed={f.stem for f in (P/'extracts').rglob('*.csv')};dictionary[dictionary.TABLENAME.isin(needed)].to_csv(P/'FIELD_DICTIONARY.csv',index=False)
    def unit(t,c):
        s=dictionary[(dictionary.TABLENAME==t)&(dictionary.FIELDNAME==c)].UNITS.dropna().unique();assert len(s)==1,(t,c,s);return s[0]
    assert unit('TST_L05B','REPR_THICKNESS')=='in'
    assert unit('TST_AC07_V2_MR_SUM','INST_MR_AVG')=='GPa'
    assert unit('ANALYSIS_TST_UNBOUND','RESILIENT_MODULUS')=='ksi'
    assert unit('MON_DEFL_DROP_DATA','DROP_LOAD')=='kPa'
    layers=read('MATERIAL_TEST/TST_L05B');layers=layers[layers.CONSTRUCTION_NO==1].sort_values('LAYER_NO',ascending=False).copy()
    layers['thickness_m']=layers.REPR_THICKNESS*.0254
    layers['top_depth_m']=layers.thickness_m.fillna(0).cumsum().shift(fill_value=0)
    layers['bottom_depth_m']=layers.top_depth_m+layers.thickness_m
    layers.to_csv(P/'LAYER_GEOMETRY.csv',index=False)
    assert np.allclose(layers.thickness_m.iloc[:3],[.0762,.1397,.65532])
    mr=read('MATERIAL_TEST/TST_AC07_V2_MR_SUM');mr['instantaneous_MPa']=mr.INST_MR_AVG*1000;mr['total_MPa']=mr.TOTAL_MR_AVG*1000
    mr.to_csv(P/'ASPHALT_MR_WITH_UNITS.csv',index=False)
    creep=read('MATERIAL_TEST/TST_AC07_V2_CREEP_COMP_SUM');cs=[c for c in creep if c.startswith('CREEP_COMP_')];values=creep[cs].to_numpy(float)
    save('MATERIAL_SCREEN.json',dict(creep_rows=len(creep),creep_nonnegative=bool((values>=0).all()),creep_monotonic_in_time=bool((np.diff(values,axis=1)>=0).all()),asphalt_MR_rows=len(mr),MR_positive=bool((mr[['instantaneous_MPa','total_MPa']]>0).all().all()),interpretation='data admissibility only; tensile creep/recoverable MR do not certify a 3D permanent strain law'))
    estar=read('MATERIAL_TEST/ANALYSIS_TST_AC_ESTAR');assert (estar.LAB_MEASURED=='N').all();assert estar.DYNAMIC_MODULUS.isna().all()
    unbound=read('MATERIAL_TEST/ANALYSIS_TST_UNBOUND');unbound['reference_MR_MPa']=unbound.RESILIENT_MODULUS*6.894757293168;unbound.to_csv(P/'UNBOUND_PROPERTIES_WITH_UNITS.csv',index=False)
    therm=read('SEASONAL_MONITORING_MRCTEMP/SMP_MRCTEMP_DEPTHS');therm['physical_layer_no']=layer(therm.THERM_DEPTH);therm.to_csv(P/'TEMPERATURE_SENSOR_LAYER_MAP.csv',index=False)
    tdr=read('SEASONAL_MONITORING/SMP_TDR_DEPTHS_LENGTH');tdr['physical_layer_no']=layer(tdr.TDR_DEPTH);tdr.to_csv(P/'MOISTURE_SENSOR_LAYER_MAP.csv',index=False)
    hours=read('SEASONAL_MONITORING_MRCTEMP/SMP_MRCTEMP_AUTO_HOUR');hours['date']=dates(hours.SMP_DATE);hours=hours[hours.date.between('1994-05-25','1996-10-17')]
    rows=[]
    for no,g in hours.groupby('THERM_NO'):
        rows.append(dict(therm_no=int(no),depth_m=float(therm.loc[therm.THERM_NO==no,'THERM_DEPTH'].iloc[0]),raw_rows=len(g),days_with_record=g.date.nunique(),total_window_days=877,temperature_min_C=g.AVG_HOUR_TEMPERATURE.min(),temperature_max_C=g.AVG_HOUR_TEMPERATURE.max(),nonempty_temperature_rows=int(g.AVG_HOUR_TEMPERATURE.notna().sum())))
    pd.DataFrame(rows).to_csv(P/'TEMPERATURE_WINDOW_COVERAGE.csv',index=False)
    # Retain native measured profile points, without inventing dense observations.
    source=R/'ablation_study/outputs/confirmation_two_anchor_profile_extraction/transverse_profiles.parquet'
    profiles=pd.read_parquet(source,filters=[('section_id','==','50_1002_CN1')]);profiles.to_parquet(P/'NATIVE_TRANSVERSE_PROFILES.parquet',index=False)
    coverage=profiles.groupby('SURVEY_DATE').agg(native_points=('x_m','size'),stations=('STATION','nunique'),device=('DEVICE_CODE','first'),footpad_spacing=('FOOTPAD_SPACING','first'),width_m=('PVMT_WIDTH','first')).reset_index();coverage.to_csv(P/'PROFILE_SURVEY_COVERAGE.csv',index=False)
    visits=read('MONITORING/MON_T_PROF_VISIT');visits.drop_duplicates().to_csv(P/'PROFILE_VISITS_DEDUPLICATED.csv',index=False)
    # Join by date/time/device/lane/CN, not exact rounded longitudinal location.
    drops=read('FWD_DROP_DATA/MON_DEFL_DROP_DATA');drops['TEST_DATE']=dates(drops.TEST_DATE)
    loc=read('FWD_DATA_WITHOUT_DROP_DATA/MON_DEFL_LOC_INFO');loc['TEST_DATE']=dates(loc.TEST_DATE)
    keys=['STATE_CODE','SHRP_ID','CONSTRUCTION_NO','TEST_DATE','TEST_TIME','DEFL_UNIT_ID','LANE_NO']
    loc=loc.rename(columns={'POINT_LOC':'metadata_point_loc_m','RECORD_STATUS':'location_record_status'})
    assert not loc.duplicated(keys).any(),'ambiguous FWD location keys'
    joined=drops.merge(loc,on=keys,how='left',validate='many_to_one',indicator=True)
    config=read('INDIRECT/MON_DEFL_DEV_CONFIG');assert not config.CONFIGURATION_NO.duplicated().any()
    joined=joined.merge(config[['CONFIGURATION_NO','PLATE_RADIUS']],on='CONFIGURATION_NO',how='left',validate='many_to_one')
    joined['point_location_delta_m']=joined.POINT_LOC-joined.metadata_point_loc_m
    joined['load_N']=joined.DROP_LOAD*1000*np.pi*(joined.PLATE_RADIUS/1000)**2
    joined['metadata_join_eligible']=(joined._merge=='both')&(joined.point_location_delta_m.abs()<=.2)&joined.PLATE_RADIUS.notna()
    joined['constitutive_role']=np.where(joined.TEST_DATE<'1994-05-25','candidate_calibration','candidate_validation')
    joined['comment_present']=joined[['COMMENTS_1','COMMENTS_2']].notna().any(axis=1)
    joined.to_parquet(P/'FWD_PREPARED_DROPS.parquet',index=False)
    save('FWD_JOIN_QA.json',dict(total_drops=len(drops),joined=int((joined._merge=='both').sum()),unmatched=int((joined._merge!='both').sum()),max_station_rounding_delta_m=float(joined.point_location_delta_m.abs().max()),point_rounding_screen_m=.2,metadata_eligible=int(joined.metadata_join_eligible.sum()),note='0.2 m is a join screen for differently rounded coordinates, not survey-registration accuracy; comments require review; load is pressure times measured plate area'))
    peakcols=[f'PEAK_DEFL_{i}' for i in range(1,10)]
    # Repeated drop summaries by measured load height, retain scatter and comments.
    pool=joined[(joined.RECORD_STATUS=='E')&joined.metadata_join_eligible&(joined.DROP_NO>=4)]
    groupkeys=['TEST_DATE','POINT_LOC','LANE_NO','CONFIGURATION_NO','DROP_HEIGHT']
    basin=pool.groupby(groupkeys).agg(drops=('DROP_NO','size'),load_mean_N=('load_N','mean'),load_sd_N=('load_N','std'),surface_temp_C=('PVMT_SURF_TEMP','median'),comment_present=('comment_present','max')).reset_index()
    means=pool.groupby(groupkeys)[peakcols].mean().reset_index();std=pool.groupby(groupkeys)[peakcols].std().reset_index().rename(columns={c:c+'_sd_um' for c in peakcols})
    basin=basin.merge(means,on=groupkeys).merge(std,on=groupkeys);basin.to_csv(P/'FWD_REPEATED_DROP_BASINS.csv',index=False)
    same=basin[basin.TEST_DATE==pd.Timestamp('1996-10-17')];same.to_csv(P/'FWD_SAME_SURVEY_19961017.csv',index=False)
    # No precision-destroying re-use of historic exported Boolean BC_LAYER_NO.
    if (P/'extracts/BACKCAL/BAKCAL_MODULUS_SECTION_LAYER.csv').exists():
        bc=read('BACKCAL/BAKCAL_MODULUS_SECTION_LAYER');assert not bc.BC_LAYER_NO.astype(str).isin(['True','False']).any();save('BACKCAL_LAYER_ID_QA.json',dict(layer_numbers=sorted(bc.BC_LAYER_NO.unique().tolist()),rows=len(bc),raw_sql_restored=True,historical_csv_rejected='BC_LAYER_NO contains True/False in old export; do not use it to assign physical layers',role='derived inverse estimate; not independent ground truth'))
    # List references to laboratory history files, without equating references with possession.
    known={f.name.lower() for f in R.rglob('*') if f.is_file() and f.suffix.lower() in ['.dat','.out','.mro','.fam','.str']}
    refs=[]
    for name in ['TST_AC07_V2_SPECIMEN_INFO','TST_AC07_V2_MR_SUM','TST_AC07_V2_CREEP_COMP_SUM']:
        d=read('MATERIAL_TEST/'+name)
        for col in d:
            if 'FILE' in col:
                for val in d[col].dropna().unique():refs.append(dict(table=name,column=col,filename=str(val),local_filename_found=str(val).lower() in known))
    pd.DataFrame(refs).to_csv(P/'LAB_HISTORY_FILE_REFERENCES.csv',index=False)
    old=json.loads((R/'continuous_3d_section_20261012/run_004/SUMMARY.json').read_text())
    save('VALIDATION_DECISION.json',dict(section='50_1002_CN1',decision='FAIL: current FEM is not qualified for physical internal-field supervision',implementation_consistency='PASS: independently replayed 1714-file preservation, seals, discrete balances and 11 trajectories',mesh_pass=old['eligibility']['S1']['mesh_pass'],time_pass=old['eligibility']['S1']['time_pass'],physical_calibration=False,unique_internal_properties=False,independent_FWD_model_comparison='NOT RUN: current mesh/time gates fail; FWD-ready observations assembled, crack and pulse-response adequacy require a successor protocol',asphalt_layers_m=[.0762,.1397],base_m=.65532,ground_truth_internal_fields_available=False,PINN_training_authorized_by_validation=False,source_profile_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),no_model_fit_or_training_this_audit=True))
    save('PARAMETER_REPLACEMENT_CONTRACT.json',dict(
        geometry=dict(asphalt_top_m=.0762,asphalt_lower_m=.1397,granular_base_m=.65532,source='TST_L05B, inch units verified in SDR dictionary',subgrade_thickness='unknown; truncation depth requires convergence, not assignment as measured',lane_width_m=3.658,model_domain_width_m='8 m remains truncation assumption',surface='native Dipstick profiles; no absolute dense laser surface, no inferred points labeled measured'),
        recoverable_material=dict(asphalt='use layer-specific MR/creep temperature tests as constraints; no fixed replacement scalar without frequency/test-mode compatibility',base_reference_MR_MPa=float(unbound.loc[unbound.LAYER_NO==2,'reference_MR_MPa'].iloc[0]),base_k1=float(unbound.loc[unbound.LAYER_NO==2,'RESILIENT_MODULUS_K1'].iloc[0]),base_k2=float(unbound.loc[unbound.LAYER_NO==2,'RESILIENT_MODULUS_K2'].iloc[0]),base_k3=float(unbound.loc[unbound.LAYER_NO==2,'RESILIENT_MODULUS_K3'].iloc[0]),base_poisson_prior=.35,base_source='ANALYSIS_TST_UNBOUND_SUPPORT: MR and k coefficients are CL expanded representative properties; Poisson ratio is D imputed, not a measured replacement; source tests not present in direct TST_UG07 tables',subgrade='no section-specific MR found in audited tables; retain unresolved bounded inference using FWD, moisture, frost, soil classification',dynamic_modulus_grid='120 predicted values; LAB_MEASURED=N, DYNAMIC_MODULUS empty; auxiliary prior only'),
        forcing=dict(temperature='join THERM_NO and measured depths; patchy historical hourly coverage; interpolation must be labeled',moisture='join TDR_NO/depth/calibration; inferred moisture from dielectric measurements, not direct strain',traffic='use counts, axle spectra and quality metadata for matching years/lane/direction; no fitted calendar-duty substitute',unknowns=['tire contact shape/pressure','vehicle speed','wheel wander','within-day passage times','construction-era stress and prior accumulated strain']),
        unresolved_physics=['permanent strain evolution and confinement response of each material','layer interface bonding/slip','crack effects and freeze-thaw/heave','load-rest recovery timing','boundary/domain convergence','absolute prior internal state'],
        strict_rule='measurement > condition-matched derived constraint > explicit prior/sensitivity; no silent replacement by empirical correlation or fitted material truth'))
    print(json.dumps(dict(extracts=len(evidence),profiles=len(profiles),FWD_rows=len(drops),FWD_joined=int((joined._merge=='both').sum()),same_survey_basins=len(same),temperature_window_rows=len(hours),decision='CURRENT FEM FAIL'),indent=2))
if __name__=='__main__':main()
