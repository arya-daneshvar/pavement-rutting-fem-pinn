"""Read-only source inspection; diagnostic estimands never replace frozen targets."""
from pathlib import Path
import io, json, shutil, subprocess, time
import numpy as np
import pandas as pd
from forecast_audit_20261007.run import RAW
from ablation_study.wire_rut import wire_reference_depths

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).parent / 'outputs'

def export(path, table):
    # Entire small metadata table is streamed by mdbtools; no database mutation.
    data = subprocess.run(['mdb-export', str(path), table], capture_output=True, check=True).stdout
    return pd.read_csv(io.BytesIO(data), dtype=str)

def physical_keys(d):
    d=d.copy()
    d['STATE_CODE']=pd.to_numeric(d.STATE_CODE).astype(int)
    d['SHRP_ID']=d.SHRP_ID.str.strip().str.zfill(4)
    return d

def endpoint(d):
    return max(d.negative_x_mm.mean(), d.positive_x_mm.mean())

def run():
    t=time.perf_counter(); OUT.mkdir(exist_ok=True)
    rows=pd.read_csv(ROOT/'forecast_audit_20261007/outputs/forecast_rows.csv')
    rows=rows[(rows.task=='next_visit') & (rows.track=='anchor_only')]
    ids=set(rows.section_id); keys={(int(s.split('_')[0]),s.split('_')[1]) for s in ids}
    source=ROOT/'01 - LTPP/SDR/SDR39 - MONITORING/Monitoring.accdb'
    visits=physical_keys(export(source,'MON_T_PROF_VISIT'))
    visits=visits[[ (int(a),b) in keys for a,b in zip(visits.STATE_CODE,visits.SHRP_ID) ]].copy()
    visits['section_id']=visits.STATE_CODE.astype(str).str.zfill(2)+'_'+visits.SHRP_ID+'_CN'+visits.CONSTRUCTION_NO
    visits['START_DATE']=pd.to_datetime(visits.START_DATE,format='%m/%d/%y %H:%M:%S',errors='coerce')
    visits.to_csv(OUT/'source_visit_inventory.csv',index=False)
    dupkeys=['STATE_CODE','SHRP_ID','CONSTRUCTION_NO','START_DATE']
    distinct=visits.drop_duplicates(dupkeys+['VISIT_NO','RUN_NUMBER'])
    repeats=distinct[distinct.duplicated(dupkeys,keep=False)].sort_values(dupkeys)
    repeats.to_csv(OUT/'source_repeat_candidates.csv',index=False)
    profiles=pd.concat([pd.read_parquet(p) for p in RAW],ignore_index=True)
    profiles=profiles[profiles.section_id.isin(ids)].drop_duplicates(['section_id','SURVEY_DATE','VISIT_NO','RUN_NUMBER','STATION','x_m'])
    # Preserve every quality column and run, including points not usable downstream.
    profiles.to_parquet(OUT/'development_source_profiles.parquet',index=False)
    extracted=profiles[['section_id','VISIT_NO','RUN_NUMBER']].astype(str).drop_duplicates()
    availability=visits.merge(extracted.assign(points_present=True),on=['section_id','VISIT_NO','RUN_NUMBER'],how='left')
    availability['points_present']=availability.points_present.fillna(False)
    availability['exclusion_reason']=np.where(availability.points_present,'retained points; quality flags preserved','not present in four extracts; device/cycle/selection or missing elevations unresolved')
    availability.to_csv(OUT/'visit_extraction_coverage.csv',index=False)
    st=pd.read_csv(ROOT/'forecast_audit_20261007/outputs/station_reconstruction.csv')
    st=st[st.section_id.isin(ids)].drop_duplicates(['section_id','SURVEY_DATE','VISIT_NO','RUN_NUMBER','STATION'])
    st['SURVEY_DATE']=pd.to_datetime(st.SURVEY_DATE)
    diagnostics=[]; transverse=[]
    for r in rows.itertuples():
        a=st[(st.section_id==r.section_id)&(st.SURVEY_DATE==r.origin_date)&st.included]
        b=st[(st.section_id==r.section_id)&(st.SURVEY_DATE==r.target_date)&st.included]
        common=sorted(set(a.STATION)&set(b.STATION))
        ca=a[a.STATION.isin(common)]; cb=b[b.STATION.isin(common)]
        full_delta=endpoint(b)-endpoint(a)
        cdelta=endpoint(cb)-endpoint(ca) if common else np.nan
        # Change on the common sample plus an exact decomposition of sample shifts.
        diagnostics.append(dict(section_id=r.section_id,device=r.device,n_origin=len(a),n_target=len(b),n_common=len(common),full_visit_origin_mm=endpoint(a),full_visit_target_mm=endpoint(b),full_visit_change_mm=full_delta,common_station_change_mm=cdelta,origin_sample_shift_mm=endpoint(a)-endpoint(ca) if common else np.nan,target_sample_shift_mm=endpoint(b)-endpoint(cb) if common else np.nan,sampling_basis_effect_on_change_mm=full_delta-cdelta,diagnostic_estimand='common labelled stations; physical registration unverified'))
        sa=a.sort_values('STATION'); sb=b.sort_values('STATION')
        grid=sa.STATION.to_numpy(); keep=(grid>=sb.STATION.min())&(grid<=sb.STATION.max())
        if keep.any():
            interp=[np.interp(grid[keep],sb.STATION,sb[col]) for col in ('negative_x_mm','positive_x_mm')]
            resampled=max(v.mean() for v in interp)
            diagnostics[-1].update(target_on_supported_origin_grid_mm=float(resampled),target_grid_resampling_effect_mm=float(endpoint(b)-resampled),n_supported_origin_stations=int(keep.sum()),nearest_target_station_distance_p95_m=float(np.percentile(np.min(np.abs(grid[:,None]-sb.STATION.to_numpy()),axis=1),95)),resampling_interpretation='linear scalar-depth interpolation, no extrapolation; different sampling basis; not recovered true registration')
        for station in common:
            pa=profiles[(profiles.section_id==r.section_id)&(pd.to_datetime(profiles.SURVEY_DATE)==r.origin_date)&(profiles.STATION==station)].sort_values('x_m')
            pb=profiles[(profiles.section_id==r.section_id)&(pd.to_datetime(profiles.SURVEY_DATE)==r.target_date)&(profiles.STATION==station)].sort_values('x_m')
            if pa.empty or pb.empty: continue
            xa=pa.x_m.to_numpy(); xb=pb.x_m.to_numpy()
            exact=len(xa)==len(xb) and np.allclose(xa,xb,atol=1e-10,rtol=0)
            # Fixed-coordinate interpolation is descriptive, with no shift fitted to outcomes.
            keep=(xa>=xb.min())&(xa<=xb.max()); diff=np.interp(xa[keep],xb,pb.elevation_mm)-pa.elevation_mm.to_numpy()[keep]
            transverse.append(dict(section_id=r.section_id,device=r.device,station=station,same_transverse_grid=exact,n_origin=len(xa),n_target=len(xb),width_change_m=float(pb.profile_width_m.iloc[0]-pa.profile_width_m.iloc[0]),offset_nearest_p95_m=float(np.percentile(np.min(np.abs(xa[:,None]-xb),axis=1),95)),profile_difference_rmse_mm=float(np.sqrt(np.mean(diff**2))),origin_gps_present=bool(pa.GPS_LATITUDE_START.notna().any()),target_gps_present=bool(pb.GPS_LATITUDE_START.notna().any()),physical_location_certified=False))
    pd.DataFrame(diagnostics).to_csv(OUT/'sampling_diagnostic.csv',index=False)
    pd.DataFrame(transverse).to_csv(OUT/'transverse_registration.csv',index=False)
    events=[]
    mr=ROOT/'01 - LTPP/SDR/SDR39 - MAINT_REHAB/Maint_Rehab.accdb'
    for table in ['MNT_HIST','MNT_IMP','RHB_IMP','RHB_LAYER']:
        d=physical_keys(export(mr,table))
        d=d[[(int(a),b) in keys for a,b in zip(d.STATE_CODE,d.SHRP_ID)]]
        d.to_csv(OUT/(table+'_original_records.csv'),index=False)
        datecols=[c for c in d if 'DATE' in c]
        for r in rows.itertuples():
            state,shrp,_=r.section_id.split('_'); g=d[(d.STATE_CODE==int(state))&(d.SHRP_ID==shrp)]
            inside=0; unparsed=0
            for c in datecols:
                dt=pd.to_datetime(g[c],format='%m/%d/%y %H:%M:%S',errors='coerce')
                inside+=int(((dt>=pd.Timestamp(r.previous_anchor_date))&(dt<=pd.Timestamp(r.target_date))).sum())
                unparsed+=int((g[c].notna()&dt.isna()).sum())
            events.append(dict(section_id=r.section_id,table=table,physical_section_records=len(g),date_columns='|'.join(datecols),dates_inside_anchor_to_target_window=inside,unparsed_dates=unparsed,absence_proves_no_intervention=False))
            if 'MAJOR_IMP_YEAR' in g:
                yr=pd.to_numeric(g.MAJOR_IMP_YEAR,errors='coerce')
                events[-1]['year_only_records_overlapping_window']=int(((yr>=pd.Timestamp(r.previous_anchor_date).year)&(yr<=pd.Timestamp(r.target_date).year)).sum())
    pd.DataFrame(events).to_csv(OUT/'intervention_check.csv',index=False)
    summary=dict(source_visits=len(visits),distinct_same_date_candidate_rows=len(repeats),source_devices=sorted(visits.DEVICE_CODE.dropna().unique().tolist()),extracted_development_points=len(profiles),host_free_gib=shutil.disk_usage(ROOT).free/2**30,database_restored=False,sql_daemon_available=False,repeatability_calibrated=False,temporal_error_correlation_estimated=False,wall_seconds=time.perf_counter()-t)
    (OUT/'measurement_result.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))

if __name__=='__main__': run()
