"""Bounded phases 1-3 audit: immutable historical inputs, no FEM/neural training.
Run from the project root: python3 -m forecast_audit_20261007.run
"""
from pathlib import Path
import hashlib
import json
import platform
import subprocess
import sys
import time
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from ablation_study.wire_rut import wire_reference_depths, coefficient_of_determination
from ablation_study.fresh_two_anchor_validation.latent_rut_state import visit_measurement_statistics, weighted_isotonic_nondecreasing
from .infer import predict

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / 'outputs'
CFG = json.loads((Path(__file__).parent/'config.json').read_text())
SURFACE = [ROOT/'ablation_study/outputs/corrected_validation/data/controlled_surface_samples.parquet', ROOT/'ablation_study/outputs/expanded_training_corrected_ensemble_data/controlled_surface_samples.parquet']
RAW = [ROOT/'tmp/phase1_profile_precheck/transverse_profiles.parquet', ROOT/'02 - First test/data/processed/transverse_profiles/transverse_profiles.parquet', ROOT/'ablation_study/outputs/fresh_two_anchor_profile_extraction/transverse_profiles.parquet', ROOT/'ablation_study/outputs/confirmation_two_anchor_profile_extraction/transverse_profiles.parquet']
BASIC = ['anchor_mm','previous_anchor_mm','anchor_gap_years','horizon_years','trend_increment_mm']
STRUCT = ['ac_thickness_mm','base_thickness_mm']
EXPOSURE = ['traffic_kesal','temperature_C','hot_days_year']


def digest(p):
    h = hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()


def metric(g):
    y=g.target_mm.to_numpy(); pred=g.prediction_mm.to_numpy(); err=pred-y
    return dict(progression_R2=coefficient_of_determination(y-g.anchor_mm,pred-g.anchor_mm),absolute_R2=coefficient_of_determination(y,pred),MAE_mm=float(np.abs(err).mean()),RMSE_mm=float(np.sqrt(np.mean(err**2))),bias_mm=float(err.mean()),n_targets=len(g),n_sections=g.section_id.nunique())


def audit_originals():
    all_stations=[]; issues=[]
    for source in RAW:
        d=pd.read_parquet(source)
        keys=['section_id','SURVEY_DATE','VISIT_NO','RUN_NUMBER','STATION']
        duplicates=d.duplicated(keys+['x_m']).sum()
        issues.append(dict(source=str(source.relative_to(ROOT)),points=len(d),sections=d.section_id.nunique(),duplicate_offsets=int(duplicates),max_index_station_delta_m=float(d.index_station_match_abs_delta_m.max()),width_gate_failed_points=int((~d.profile_width_usable.fillna(False)).sum()),wire_gate_failed_points=int((~d.wire_roundtrip_within_tolerance.fillna(False)).sum()),source_duplicate_elevation_points=int(d.ELEVATION_SOURCE_DUPLICATE_COUNT.gt(1).sum())))
        for key,g in d.groupby(keys,dropna=False,sort=False):
            g=g.sort_values('x_m')
            if g.x_m.duplicated().any(): raise RuntimeError(f'Duplicate source offsets: {key}')
            if not np.isfinite(g[['x_m','elevation_mm']].to_numpy(float)).all(): raise RuntimeError(f'Nonfinite source profile: {key}')
            w=wire_reference_depths(g.x_m.to_numpy(),g.elevation_mm.to_numpy())
            # Source half-lane convention is reversed relative to generic helper.
            row=dict(zip(keys,key)); row.update(source=str(source.relative_to(ROOT)),negative_x_mm=w['LLH'],positive_x_mm=w['RLH'],published_LLH_mm=pd.to_numeric(g.LLH_DEPTH_WIRE_REF.iloc[0],errors='coerce'),published_RLH_mm=pd.to_numeric(g.RLH_DEPTH_WIRE_REF.iloc[0],errors='coerce'),device=str(g.DEVICE_CODE.iloc[0]),width_m=float(g.profile_width_m.iloc[0]),n_points=len(g),included=str(g.SECTION_STAT_INCLUDE_FLAG.iloc[0]).upper() in {'1','Y','TRUE','T'},usable=bool(g.initial_fem_profile_usable.fillna(False).all()),station_delta_m=float(g.index_station_match_abs_delta_m.max()))
            all_stations.append(row)
    st=pd.DataFrame(all_stations)
    st.SURVEY_DATE=pd.to_datetime(st.SURVEY_DATE)
    # Identical station records across source extracts are provenance copies, not repeats.
    k=['section_id','SURVEY_DATE','VISIT_NO','RUN_NUMBER','STATION']
    st['copied_source_record']=st.duplicated(k,keep=False)
    st.to_csv(OUT/'station_reconstruction.csv',index=False)
    overlap=st.groupby(k)[['negative_x_mm','positive_x_mm']].agg(['min','max'])
    conflicts=(overlap[('negative_x_mm','max')]-overlap[('negative_x_mm','min')]).abs().gt(1e-8) | (overlap[('positive_x_mm','max')]-overlap[('positive_x_mm','min')]).abs().gt(1e-8)
    overlap[conflicts].to_csv(OUT/'source_overlap_conflicts.csv')
    if conflicts.any(): raise RuntimeError('Source copies disagree; resolve before progression scoring')
    st=st.drop_duplicates(k,keep='first')
    st['LLH_delta_mm']=st.positive_x_mm-st.published_LLH_mm
    st['RLH_delta_mm']=st.negative_x_mm-st.published_RLH_mm
    pd.DataFrame(issues).to_csv(OUT/'source_geometry_audit.csv',index=False)
    visits=[]
    for key,g in st[st.included].groupby(k[:4],sort=True):
        a=g.negative_x_mm.to_numpy();b=g.positive_x_mm.to_numpy();n=len(g)
        value=max(a.mean(),b.mean());se=np.nan
        if n>1:
            loo=np.asarray([max(np.delete(a,i).mean(),np.delete(b,i).mean()) for i in range(n)])
            se=float(np.sqrt((n-1)/n*np.square(loo-loo.mean()).sum()))
        visits.append(dict(zip(k[:4],key))|dict(wire_mm=value,station_sampling_se_mm=se,n_stations=n,station_set='|'.join(map(str,sorted(g.STATION))),device='|'.join(sorted(set(g.device))),width_m=g.width_m.median(),width_regime_m=round(g.width_m.median()/0.02)*0.02,all_stations_usable=bool(g.usable.all()),published_max_mean_mm=max(g.published_LLH_mm.mean(),g.published_RLH_mm.mean())))
    v=pd.DataFrame(visits); v.to_csv(OUT/'original_visit_audit.csv',index=False)
    observations=pd.read_csv(ROOT/'02 - First test/data/interim/rutting_observations_all_gps1.csv',dtype={'SHRP_ID':str,'VISIT_NO':str,'RUN_NUMBER':str})
    observations['SURVEY_DATE']=pd.to_datetime(observations.SURVEY_DATE)
    obskeys=['section_id','SURVEY_DATE','VISIT_NO','RUN_NUMBER']
    observations=observations[obskeys+['MAX_MEAN_DEPTH_WIRE_REF','valid_observation','CONSTRUCTION_DATE','TRAFFIC_OPEN_DATE']].drop_duplicates(obskeys)
    published=v.merge(observations,on=obskeys,how='left',validate='one_to_one')
    published['delta_reconstructed_vs_analysis_mm']=published.wire_mm-published.MAX_MEAN_DEPTH_WIRE_REF
    published['delta_index_mean_vs_analysis_mm']=published.published_max_mean_mm-published.MAX_MEAN_DEPTH_WIRE_REF
    published.to_csv(OUT/'published_visit_summary_audit.csv',index=False)
    pairs=[]; repeats=[]
    for section,g in v.groupby('section_id'):
        g=g.sort_values(['SURVEY_DATE','VISIT_NO','RUN_NUMBER'])
        for date,r in g.groupby('SURVEY_DATE'):
            for i in range(len(r)):
                for j in range(i+1,len(r)):
                    l,h=r.iloc[i],r.iloc[j]
                    repeats.append(dict(section_id=section,date=date,first_visit=l.VISIT_NO,second_visit=h.VISIT_NO,first_run=l.RUN_NUMBER,second_run=h.RUN_NUMBER,delta_mm=h.wire_mm-l.wire_mm,same_device=l.device==h.device,same_width=l.width_regime_m==h.width_regime_m,same_station_set=l.station_set==h.station_set))
        unique=g.drop_duplicates('SURVEY_DATE',keep='first')
        for i in range(1,len(unique)):
            l,h=unique.iloc[i-1],unique.iloc[i]
            pairs.append(dict(section_id=section,start_date=l.SURVEY_DATE,end_date=h.SURVEY_DATE,days=(h.SURVEY_DATE-l.SURVEY_DATE).days,delta_mm=h.wire_mm-l.wire_mm,sampling_difference_se_mm=np.hypot(l.station_sampling_se_mm,h.station_sampling_se_mm),same_device=l.device==h.device,same_width=l.width_regime_m==h.width_regime_m,same_station_set=l.station_set==h.station_set,both_usable=l.all_stations_usable and h.all_stations_usable))
    p=pd.DataFrame(pairs); p.to_csv(OUT/'observed_progression_audit.csv',index=False)
    pd.DataFrame(repeats,columns=['section_id','date','first_visit','second_visit','first_run','second_run','delta_mm','same_device','same_width','same_station_set']).to_csv(OUT/'repeat_measurements.csv',index=False)
    valid=st[st.included & st.usable]
    summary=dict(n_source_points=sum(r['points'] for r in issues),n_unique_station_profiles=len(st),n_visits=len(v),n_sections=v.section_id.nunique(),n_same_date_repeat_pairs=len(repeats),source_copy_station_profiles=int(st.copied_source_record.sum()),wire_delta_abs_p95_mm=float(np.nanpercentile(np.abs(valid[['LLH_delta_mm','RLH_delta_mm']].to_numpy()),95)),wire_delta_abs_max_mm=float(np.nanmax(np.abs(valid[['LLH_delta_mm','RLH_delta_mm']].to_numpy()))),adjacent_pairs=len(p),decrease_fraction=float(p.delta_mm.lt(0).mean()),median_abs_progression_mm=float(p.delta_mm.abs().median()),changed_device_pairs=int((~p.same_device).sum()),changed_width_pairs=int((~p.same_width).sum()),changed_station_set_pairs=int((~p.same_station_set).sum()))
    summary.update(source_overlap_conflicts=int(conflicts.sum()),published_summary_matched_visits=int(published.MAX_MEAN_DEPTH_WIRE_REF.notna().sum()),published_summary_missing_visits=int(published.MAX_MEAN_DEPTH_WIRE_REF.isna().sum()),published_visit_delta_abs_p95_mm=float(published.delta_reconstructed_vs_analysis_mm.abs().quantile(.95)),published_visit_delta_abs_max_mm=float(published.delta_reconstructed_vs_analysis_mm.abs().max()),index_mean_vs_analysis_abs_max_mm=float(published.delta_index_mean_vs_analysis_mm.abs().max()))
    (OUT/'measurement_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    return summary


def prior_exposures(traffic, climate, state, shrp, origin, horizon):
    # End of YEAR plus an additional complete year: conservative occurrence proxy.
    max_year=origin.year-CFG['minimum_annual_proxy_lag_years']
    def select(d):
        mask=d.STATE_CODE.eq(state)&d.SHRP_ID.astype(str).str.zfill(4).eq(str(shrp).zfill(4))&d.YEAR.le(max_year)
        return d[mask].sort_values('YEAR')
    t=select(traffic).dropna(subset=['KESAL_YEAR']);c=select(climate)
    return dict(traffic_kesal=float(t.KESAL_YEAR.iloc[-1])*horizon if len(t) else np.nan,temperature_C=float(c.MEAN_ANN_TEMP_AVG.mean()),hot_days_year=float(c.DAYS_ABOVE_32_C_YR.mean()),traffic_latest_source_year=int(t.YEAR.max()) if len(t) else None,climate_latest_source_year=int(c.YEAR.max()) if len(c) else None)


def development_rows():
    surface=pd.concat([pd.read_parquet(p) for p in SURFACE],ignore_index=True)
    stats=visit_measurement_statistics(surface)
    stats.to_csv(OUT/'development_measurement_statistics.csv',index=False)
    traffic=pd.read_csv(ROOT/'02 - First test/data/interim/traffic_annual.csv',dtype={'SHRP_ID':str})
    climate=pd.read_csv(ROOT/'02 - First test/data/interim/climate_annual.csv',dtype={'SHRP_ID':str})
    candidates=pd.read_csv(ROOT/'02 - First test/data/interim/gps1_candidate_cycles.csv',dtype={'SHRP_ID':str}).set_index('section_id')
    rows=[]
    for section,g in stats.groupby('section_id'):
        a=g[g.prediction_horizon_index.eq(1)].iloc[0];b=g[g.prediction_horizon_index.eq(2)].iloc[0]
        gap=(b.target_date-a.target_date).days/365.25
        future=g[g.prediction_horizon_index.gt(2)].sort_values('target_date')
        if len(future)==0: raise ValueError('Missing next visit')
        for horizon_task in ['next_visit','at_least_730_days']:
            eligible=future if horizon_task=='next_visit' else future[(future.target_date-b.target_date).dt.days.ge(730)]
            if eligible.empty: continue
            target=eligible.iloc[0]; h=(target.target_date-b.target_date).days/365.25
            points=surface[surface.section_id.eq(section)&pd.to_datetime(surface.target_date).eq(target.target_date)]
            previous=surface[surface.section_id.eq(section)&surface.prediction_horizon_index.eq(2)].iloc[0]
            origin=prior_exposures(traffic,climate,int(previous.STATE_CODE),str(previous.SHRP_ID),b.target_date,h)
            # Sum all intervening intervals, not only the final interval for a long horizon.
            interval=surface[surface.section_id.eq(section)&surface.prediction_horizon_index.gt(2)&surface.prediction_horizon_index.le(target.prediction_horizon_index)].groupby('prediction_horizon_index').first()
            conditional=dict(traffic_kesal=float(interval.traffic_expected_interval_kesal.sum()),temperature_C=float(np.average(interval.climate_interval_mean_air_temperature_C,weights=interval.prediction_interval_days)),hot_days_year=float(np.average(interval.climate_interval_days_above_32C,weights=interval.prediction_interval_days)))
            base=dict(section_id=section,task=horizon_task,origin_date=b.target_date,target_date=target.target_date,previous_anchor_date=a.target_date,anchor_mm=b.observed_wire_rut_mm,previous_anchor_mm=a.observed_wire_rut_mm,anchor_gap_years=gap,horizon_years=h,trend_increment_mm=(b.observed_wire_rut_mm-a.observed_wire_rut_mm)*h/gap,anchor_se_mm=b.wire_rut_jackknife_se_mm,previous_anchor_se_mm=a.wire_rut_jackknife_se_mm,target_se_mm=target.wire_rut_jackknife_se_mm,target_mm=target.observed_wire_rut_mm,ac_thickness_mm=float(previous.ac_thickness_mm),base_thickness_mm=float(previous.base_thickness_mm),device=str(candidates.loc[section,'device_codes']),events_inside_survey_window=int(candidates.loc[section,'events_inside_survey_window']),geometry_metadata_verification='existing frozen source selection and point audit; no new database restore')
            rows.append(base|dict(track='anchor_only',traffic_kesal=np.nan,temperature_C=np.nan,hot_days_year=np.nan))
            rows.append(base|dict(track='origin_proxy',**origin))
            rows.append(base|dict(track='conditional_interval',**conditional))
    d=pd.DataFrame(rows)
    if d[d.task.eq('next_visit') & d.track.eq('anchor_only')].section_id.nunique()!=17: raise RuntimeError('Development cohort changed')
    d.to_csv(OUT/'forecast_rows.csv',index=False)
    return d


def audit_eligibility(rows):
    v=pd.read_csv(OUT/'original_visit_audit.csv',dtype={'VISIT_NO':str,'RUN_NUMBER':str},parse_dates=['SURVEY_DATE'])
    rows=rows[(rows.task=='next_visit')&(rows.track=='anchor_only')]
    result=[]
    for r in rows.itertuples():
        dates=[pd.Timestamp(r.previous_anchor_date),pd.Timestamp(r.origin_date),pd.Timestamp(r.target_date)]
        g=v[v.section_id.eq(r.section_id)&v.SURVEY_DATE.isin(dates)].sort_values('SURVEY_DATE')
        if len(g)!=3: raise RuntimeError(f'Original three-visit coverage mismatch: {r.section_id}')
        sets=[set(x.split('|')) for x in g.station_set]
        result.append(dict(section_id=r.section_id,previous_anchor_date=dates[0],origin_date=dates[1],next_target_date=dates[2],device_codes='|'.join(sorted(set(g.device))),width_min_m=float(g.width_m.min()),width_max_m=float(g.width_m.max()),same_width_regime=g.width_regime_m.nunique()==1,station_counts='|'.join(map(str,g.n_stations)),common_station_count=len(set.intersection(*sets)),same_station_set=sets[0]==sets[1]==sets[2],all_source_stations_usable=bool(g.all_stations_usable.all()),events_inside_locked_window=r.events_inside_survey_window,progression_mm=r.target_mm-r.anchor_mm,horizon_days=round(r.horizon_years*365.25),sampling_difference_se_mm=float(np.hypot(r.anchor_se_mm,r.target_se_mm))))
    eligibility=pd.DataFrame(result);eligibility.to_csv(OUT/'development_eligibility.csv',index=False)
    if not eligibility.same_width_regime.all() or not eligibility.events_inside_locked_window.eq(0).all():
        raise RuntimeError('Frozen primary measurement/maintenance gate failed')
    # More than one construction cycle from a physical section cannot span fitted stages.
    physical=rows.section_id.str.replace(r'_CN.*$','',regex=True)
    if physical.duplicated().any():raise RuntimeError('Use physical-section grouping for multiple cycles')
    return eligibility


def fit_ridge(d, features, alpha):
    if d.section_id.nunique()<2: raise ValueError('Insufficient training sections')
    m=make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),StandardScaler(),Ridge(alpha=alpha))
    m.fit(d[features],d.target_mm-d.anchor_mm)
    return m


def choose_alpha(d, features):
    losses=[]
    for alpha in CFG['ridge_alpha_grid']:
        errors=[]
        for inner in sorted(d.section_id.unique()):
            train=d[d.section_id.ne(inner)]; val=d[d.section_id.eq(inner)]
            m=fit_ridge(train,features,alpha)
            errors.extend(((val.anchor_mm+m.predict(val[features]))-val.target_mm).to_numpy())
        losses.append(np.mean(np.square(errors)))
    return CFG['ridge_alpha_grid'][int(np.argmin(losses))]


def choose_trend(d):
    # No fitted transformations for this one-parameter, regularized anchored trend.
    return min(CFG['trend_shrinkage_grid'],key=lambda c:np.mean(np.square(d.anchor_mm+c*d.trend_increment_mm-d.target_mm)))


def bundle_from(m, features, alpha, sections):
    im,sc,r=m.steps[0][1],m.steps[1][1],m.steps[2][1]
    return dict(schema_version='fem_free_compact_baseline_1',status='development_baseline_not_physics_model',features=features,imputer_median=im.statistics_.tolist(),mean=sc.mean_.tolist(),scale=sc.scale_.tolist(),coef=r.coef_.tolist(),intercept=float(r.intercept_),alpha=alpha,training_sections=sections,progression_target='observed target minus raw second anchor',section_adaptation='none',future_labels_required=False,FEM_required=False)


def run_baselines(rows):
    predictions=[]; registry=[]
    for (task,track),d in rows.groupby(['task','track']):
        features=BASIC if track=='anchor_only' else BASIC+STRUCT+EXPOSURE
        for outer in sorted(d.section_id.unique()):
            train=d[d.section_id.ne(outer)];test=d[d.section_id.eq(outer)]
            alpha=choose_alpha(train,features);shrink=choose_trend(train)
            m=fit_ridge(train,features,alpha)
            assert outer not in set(train.section_id)
            b=bundle_from(m,features,alpha,sorted(train.section_id.unique()))
            fold_dir=OUT/'fold_bundles'/task/track;fold_dir.mkdir(parents=True,exist_ok=True)
            (fold_dir/(outer+'.json')).write_text(json.dumps(b,indent=2)+'\n')
            variants={'raw_persistence':test.anchor_mm.to_numpy(),'smoothed_persistence':(CFG['smooth_anchor_recent_weight']*test.anchor_mm+(1-CFG['smooth_anchor_recent_weight'])*test.previous_anchor_mm).to_numpy(),'regularized_trend':(test.anchor_mm+shrink*test.trend_increment_mm).to_numpy(),'compact_data_only':test.anchor_mm.to_numpy()+m.predict(test[features])}
            for floor in CFG['latent_noise_floor_sensitivity_mm']:
                estimates=[]
                for r in test.itertuples():
                    state=weighted_isotonic_nondecreasing(np.asarray([r.previous_anchor_mm,r.anchor_mm]),1/(np.square([r.previous_anchor_se_mm,r.anchor_se_mm])+floor**2))[-1]
                    estimates.append(state)
                variants[f'isotonic_sensitivity_floor_{floor}']=estimates
            for name,pred in variants.items():
                result=test.copy();result['prediction_mm']=pred;result['model']=name;predictions.append(result)
            registry.append(dict(task=task,track=track,outer_section=outer,training_sections='|'.join(sorted(train.section_id.unique())),alpha=alpha,trend_shrinkage=shrink,features='|'.join(features),outer_in_fit=False,outer_in_tuning=False,inner_full_preprocessing_refit=True))
    p=pd.concat(predictions,ignore_index=True)
    p.to_csv(OUT/'baseline_predictions.csv',index=False)
    pd.DataFrame(registry).to_csv(OUT/'fold_registry.csv',index=False)
    metrics=[dict(task=t,track=k,model=m,**metric(g)) for (t,k,m),g in p.groupby(['task','track','model'])]
    pd.DataFrame(metrics).to_csv(OUT/'baseline_metrics.csv',index=False)
    section=[dict(task=t,track=k,model=m,section_id=s,**metric(g)) for (t,k,m,s),g in p.groupby(['task','track','model','section_id'])]
    pd.DataFrame(section).to_csv(OUT/'section_metrics.csv',index=False)
    boot=[];rng=np.random.default_rng(CFG['bootstrap_seed'])
    for (task,track),g in p.groupby(['task','track']):
        # One target per section: resample complete sections with identical draws for all models.
        models=sorted(g.model.unique());sections=sorted(g.section_id.unique())
        ordered={name:g[g.model.eq(name)].set_index('section_id').loc[sections] for name in models}
        n=len(sections);draws=rng.integers(0,n,size=(CFG['bootstrap_replicates'],n))
        ref=ordered['raw_persistence'];y=ref.target_mm.to_numpy();a=ref.anchor_mm.to_numpy()
        for name in models:
            errors=ordered[name].prediction_mm.to_numpy()-y
            prog=y-a;ys=y[draws];ps=prog[draws];mse=np.mean(errors[draws]**2,axis=1)
            denom=np.mean((ps-ps.mean(axis=1)[:,None])**2,axis=1)
            absden=np.mean((ys-ys.mean(axis=1)[:,None])**2,axis=1)
            vals={'RMSE_mm':np.sqrt(mse),'MAE_mm':np.mean(np.abs(errors[draws]),axis=1),'bias_mm':np.mean(errors[draws],axis=1),'progression_R2':np.divide(-mse,denom,out=np.full_like(mse,np.nan),where=denom>0)+1,'absolute_R2':np.divide(-mse,absden,out=np.full_like(mse,np.nan),where=absden>0)+1}
            for control in ['raw_persistence','smoothed_persistence','compact_data_only']:
                ce=ordered[control].prediction_mm.to_numpy()-y
                vals['RMSE_gain_vs_'+control]=np.sqrt(np.mean(ce[draws]**2,axis=1))-np.sqrt(mse)
            for quantity,v in vals.items():
                boot.append(dict(task=task,track=track,model=name,quantity=quantity,low_95=float(np.nanpercentile(v,2.5)),high_95=float(np.nanpercentile(v,97.5)),finite_replicates=int(np.isfinite(v).sum())))
    pd.DataFrame(boot).to_csv(OUT/'section_bootstrap_intervals.csv',index=False)
    return p,pd.DataFrame(metrics)


def main():
    start=time.perf_counter();OUT.mkdir(exist_ok=True)
    historic=ROOT/'ablation_study/outputs/confirmation_two_anchor_evaluation_corrected_keys'
    protected=[p for p in historic.rglob('*') if p.is_file()]
    # Protect exact historical failure artifacts by checksum; do not rewrite them.
    before={str(p.relative_to(ROOT)):digest(p) for p in protected}
    (OUT/'historical_failure_freeze.json').write_text(json.dumps(dict(classification='historical inspected failure; never untouched again',files=before),indent=2)+'\n')
    sources=[*RAW,*SURFACE,ROOT/'02 - First test/data/interim/traffic_annual.csv',ROOT/'02 - First test/data/interim/climate_annual.csv',ROOT/'02 - First test/data/interim/gps1_candidate_cycles.csv',ROOT/'02 - First test/data/interim/rutting_observations_all_gps1.csv',ROOT/'ablation_study/wire_rut.py',ROOT/'ablation_study/fresh_two_anchor_validation/latent_rut_state.py',ROOT/'ablation_study/fem_free_absolute/model.py',ROOT/'ablation_study/build_data.py']
    (OUT/'protocol_before_scoring.json').write_text(json.dumps(CFG,indent=2)+'\n')
    summary=audit_originals();rows=development_rows();eligibility=audit_eligibility(rows);pred,metrics=run_baselines(rows)
    primary=rows[rows.task.eq('next_visit') & rows.track.eq('anchor_only')]
    features=BASIC;alpha=choose_alpha(primary,features);m=fit_ridge(primary,features,alpha)
    bundle=bundle_from(m,features,alpha,sorted(primary.section_id.unique()))
    bundle_path=OUT/'inference_bundle.json';bundle_path.write_text(json.dumps(bundle,indent=2)+'\n')
    # Replay genuinely out-of-section fold bundles, not a refit of evaluation labels.
    payload=[];expected=[]
    for r in primary.itertuples():
        bpath=OUT/'fold_bundles/next_visit/anchor_only'/f'{r.section_id}.json'
        inputs={c:float(getattr(r,c)) for c in features}
        ip=OUT/'clean_replay_inputs.json';ip.write_text(json.dumps([inputs]))
        replay=json.loads(subprocess.check_output([sys.executable,str(Path(__file__).parent/'infer.py'),str(bpath),str(ip)],text=True))[0]['prediction_mm']
        expected_value=float(pred[(pred.task=='next_visit')&(pred.track=='anchor_only')&(pred.section_id==r.section_id)&(pred.model=='compact_data_only')].prediction_mm.iloc[0])
        expected.append(abs(replay-expected_value));payload.append(inputs)
    (OUT/'clean_replay_inputs.json').write_text(json.dumps(payload,indent=2)+'\n')
    for path,h in before.items():
        if digest(ROOT/path)!=h: raise RuntimeError('Historical benchmark changed')
    audit=dict(schema_version='phase1_4_existing_evidence_1',runtime_seconds=time.perf_counter()-start,python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,sources={str(p.relative_to(ROOT)):digest(p) for p in sources},code={p.name:digest(p) for p in Path(__file__).parent.glob('*.py')},config_sha256=digest(Path(__file__).parent/'config.json'),historical_files_preserved=len(before),clean_FEM_disabled_fold_replay_max_delta_mm=max(expected),new_neural_training=False,new_FEM=False,reserved_uninspected_cohort_verified=False,measurement_audit=summary)
    (OUT/'run_manifest.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(metrics[(metrics.task=='next_visit')&~metrics.model.str.startswith('isotonic')].to_string(index=False));print(json.dumps(summary,indent=2));print('Runtime',audit['runtime_seconds'])


if __name__=='__main__':main()
