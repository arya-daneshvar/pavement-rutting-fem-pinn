from pathlib import Path
import hashlib,json,platform
import numpy as np
import pandas as pd
import joblib, sklearn
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor

H=Path(__file__).resolve().parent; R=H.parent
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def score(g):
    e=g.prediction_mm-g.Y_mm
    q=g.assign(a=abs(e),s=e**2,w=abs(e)<=2).groupby('physical_id')[['a','s','w']].mean()
    return dict(rows=len(g),sections=len(q),MAE_mm=float(abs(e).mean()),RMSE_mm=float(np.sqrt((e**2).mean())),section_MAE_mm=float(q.a.mean()),section_RMSE_mm=float(np.sqrt(q.s.mean())),section_fraction_within_2mm=float(q.w.mean()))
def main():
    out=H/'dated_run_001';out.mkdir(exist_ok=False)
    a=R/'multisection_field_20261102/audit_001'
    files=[R/'brute_force_rutting_20261017/dataset.csv',a/'CYCLE_EVIDENCE.csv',a/'SPLITS.csv',a/'TARGETS.csv',a/'EXPERIMENT_SECTION.csv',H/'TEMPORAL_PROTOCOL.md',H/'temporal_run.py']
    (out/'SOURCE_SEAL.json').write_text(json.dumps({str(p.relative_to(R)):digest(p) for p in files},indent=2))
    d=pd.read_csv(files[0]); c=pd.read_csv(files[1]);s=pd.read_csv(files[2]);t=pd.read_csv(files[3])
    d=d.merge(c[['section_id','CONSTRUCTION_DATE','date_conflict','construction_after_first','events_during_surveys','events_missing_date','CN_ASSIGN_DATE']],on='section_id',validate='many_to_one').merge(s,left_on=['section_id','physical_id','target_date'],right_on=['section_id','physical_id','SURVEY_DATE'],validate='one_to_one')
    d=d.merge(t[['section_id','SURVEY_DATE','Y_mm']],on=['section_id','SURVEY_DATE'],validate='one_to_one')
    assert np.allclose(d.Y_mm,d.target_mm)
    x=pd.read_csv(files[4],dtype={'SHRP_ID':str})
    x['section_id']=x.STATE_CODE.astype(int).astype(str).str.zfill(2)+'_'+x.SHRP_ID.str.zfill(4)+'_CN'+x.CONSTRUCTION_NO.astype(int).astype(str)
    cls=x.groupby('section_id').PAVEMENT_FAMILY.agg(lambda v:'|'.join(sorted(set(v.dropna()))))
    d['pavement_class']=d.section_id.map(cls)
    age=(pd.to_datetime(d.target_date)-pd.to_datetime(d.CONSTRUCTION_DATE)).dt.days/365.25
    d['forecast_age_years']=age
    material_specs={'TST_AC01':{'CORE_AVG_THICKNESS':'dated_core_thickness_native'},'TST_AC02':{'BSG':'dated_bulk_specific_gravity','WATER_ABS':'dated_water_absorption_native'},'TST_AC03':{'MAX_SPEC_GRAVITY':'dated_max_specific_gravity'},'TST_AC04':{'ASPHALT_CONTENT_MEAN':'dated_asphalt_content_native'}}
    ledger=[];dated_features=[]
    for table,fields in material_specs.items():
        source=H/'temporal_audit_001'/(table+'.csv');files.append(source)
        raw=pd.read_csv(source,dtype={'SHRP_ID':str});raw['section_id']=raw.physical_id+'_CN'+raw.CONSTRUCTION_NO.astype(int).astype(str)
        raw['test_date']=pd.to_datetime(raw.TEST_DATE,errors='coerce',format='mixed')
        raw=raw[raw.RECORD_STATUS.eq('E')]
        groups={k:g for k,g in raw.groupby('section_id')}
        for sourcecol,feature in fields.items():
            dated_features.append(feature);values=[]
            for _,r in d.iterrows():
                g=groups.get(r.section_id,raw.iloc[:0]);cutoff=pd.Timestamp(r.origin_date)-pd.DateOffset(years=1)
                v=pd.to_numeric(g[sourcecol],errors='coerce');valid=v.ge(0) if sourcecol=='WATER_ABS' else v.gt(0)
                keep=g.test_date.lt(cutoff)&valid
                value=float(v[keep].median()) if keep.any() else np.nan;values.append(value)
                ledger.append(dict(row_id=r.row_id,field=feature,value=value,n_records=int(keep.sum()),latest_test_date=str(g.loc[keep,'test_date'].max()),cutoff_date=str(cutoff),test_table=table,availability='assumed local availability after one year; release date unverified'))
            d[feature]=values
    pd.DataFrame(ledger).to_csv(out/'DATED_INPUT_LEDGER.csv',index=False)
    (out/'SOURCE_SEAL.json').write_text(json.dumps({str(p.relative_to(R)):digest(p) for p in files},indent=2))
    checks={'class_not_ACUB':d.pavement_class.ne('ACUB'),'age_outside_2_20':~age.between(2,20),'construction_not_before_origin':~(pd.to_datetime(d.CONSTRUCTION_DATE)<pd.to_datetime(d.origin_date)),'date_conflict':d.date_conflict|d.construction_after_first,'assignment_not_before_origin':~(pd.to_datetime(d.CN_ASSIGN_DATE)<pd.to_datetime(d.origin_date)),'traffic_missing':~d.historical_annual_kesal.gt(0),'climate_missing':d.historical_MEAN_ANN_TEMP_AVG.isna(),'dated_core_missing':d.dated_core_thickness_native.isna(),'dated_material_missing':d[dated_features[1:]].isna().all(axis=1)}
    d['exclusion_reason']=['|'.join(k for k,v in checks.items() if v.iloc[i]) for i in range(len(d))]
    d.to_csv(out/'COHORT_AUDIT.csv',index=False);d=d[d.exclusion_reason.eq('')].copy().reset_index(drop=True)
    features=['forecast_age_years']+dated_features+['historical_annual_kesal','historical_MEAN_ANN_TEMP_AVG','historical_MAX_ANN_TEMP_AVG','historical_DAYS_ABOVE_32_C_YR','historical_DAYS_BELOW_0_C_YR','historical_FREEZE_INDEX_YR','historical_FREEZE_THAW_YR']
    d['log_age']=np.log1p(d.forecast_age_years)
    d['log_exposure']=np.log1p(d.historical_annual_kesal*d.forecast_age_years)
    train=d.evaluation_role.eq('training');dev=d.evaluation_role.eq('development')
    counts=d.groupby('evaluation_role').agg(rows=('row_id','size'),sections=('physical_id','nunique'));counts.to_csv(out/'COUNTS.csv')
    assert all(counts.loc[k,'sections']>=5 for k in ['training','development','section_holdout']),counts
    roles=d.groupby('physical_id').section_role.nunique();assert roles.max()==1
    weights=1/d.loc[train].groupby('physical_id').physical_id.transform('size');weights*=len(weights)/weights.sum()
    settings={'features':features,'counts':counts.to_dict(),'availability_gate':False,'environment':{'python':platform.python_version(),'sklearn':sklearn.__version__}}
    (out/'SETTINGS_BEFORE_FIT.json').write_text(json.dumps(settings,indent=2))
    predictions=[];bundles={}
    for name,cols in [('median',[]),('age_linear',['forecast_age_years']),('exposure_power',['log_age','log_exposure']),('ridge',features),('boosting',features)]:
        models=[];pred=[]
        for seed in ([17,29,43] if name=='boosting' else [17]):
            if name=='median':
                v=d.loc[train,['Y_mm']].assign(w=weights).sort_values('Y_mm');m=float(v.loc[v.w.cumsum().ge(v.w.sum()/2),'Y_mm'].iloc[0]);p=np.full(len(d),m)
            else:
                estimator=HistGradientBoostingRegressor(max_iter=200,max_leaf_nodes=7,l2_regularization=10,learning_rate=.05,random_state=seed) if name=='boosting' else Ridge(alpha=10)
                m=make_pipeline(SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True),StandardScaler(),estimator)
                m.fit(d.loc[train,cols],d.loc[train,'Y_mm'],**{m.steps[-1][0]+'__sample_weight':weights.to_numpy()});p=np.maximum(0,m.predict(d[cols]))
            models.append(m);pred.append(p)
        bundle=dict(models=models,features=cols,training_rows=d.loc[train,'row_id'].tolist());bundles[name]=bundle;joblib.dump(bundle,out/(name+'.joblib'))
        g=d[['row_id','physical_id','section_id','target_date','origin_date','evaluation_role','Y_mm']].copy();g['model']=name;g['prediction_mm']=np.mean(pred,axis=0);predictions.append(g)
        replay=np.mean([np.full(len(d),m) if isinstance(m,float) else np.maximum(0,m.predict(d[cols])) for m in joblib.load(out/(name+'.joblib'))['models']],axis=0)
        assert np.allclose(replay,g.prediction_mm,atol=1e-10)
    p=pd.concat(predictions);p.to_csv(out/'PREDICTIONS.csv',index=False)
    metrics=pd.DataFrame([dict(model=n,evaluation_role=r,**score(g)) for (n,r),g in p.groupby(['model','evaluation_role'])]);metrics.to_csv(out/'METRICS.csv',index=False)
    dv=metrics[metrics.evaluation_role.eq('development')].set_index('model').section_RMSE_mm
    candidate=dv.loc[['ridge','boosting']].idxmin();baseline=dv.loc[['median','age_linear','exposure_power']].idxmin()
    h=p[p.evaluation_role.eq('section_holdout')];q=h.pivot(index=['row_id','physical_id','Y_mm'],columns='model',values='prediction_mm').reset_index()
    diff=q.assign(delta=(q[candidate]-q.Y_mm)**2-(q[baseline]-q.Y_mm)**2).groupby('physical_id').delta.mean().to_numpy()
    rng=np.random.default_rng(20261103);boot=rng.choice(diff,(10000,len(diff)),replace=True).mean(axis=1);ci=np.quantile(boot,[.025,.975]).tolist()
    z=metrics[(metrics.model.eq(candidate))&metrics.evaluation_role.eq('section_holdout')].iloc[0];b=metrics[(metrics.model.eq(baseline))&metrics.evaluation_role.eq('section_holdout')].iloc[0]
    gates=dict(MAE_le_2=bool(z.section_MAE_mm<=2),RMSE_le_3=bool(z.section_RMSE_mm<=3),RMSE_improvement_ge_10pct=bool(z.section_RMSE_mm<=.9*b.section_RMSE_mm),paired_MSE_CI_below_zero=bool(ci[1]<0),forecast_origin_availability=False)
    result=dict(selected_candidate=candidate,selected_baseline=baseline,selection='development section-balanced RMSE only',paired_section_MSE_difference_CI95=ci,gates=gates,all_pass=all(gates.values()),checkpoint_replay=True,holdout_exposure='retrospective previously inspected sections')
    (out/'DECISION.json').write_text(json.dumps(result,indent=2))
    per=p.assign(error=lambda g:g.prediction_mm-g.Y_mm);per['absolute_error_mm']=abs(per.error);per.sort_values('absolute_error_mm',ascending=False).head(100).to_csv(out/'LARGEST_ERRORS.csv',index=False)
    pd.DataFrame([dict(model=n,evaluation_role=r,physical_id=i,**score(g)) for (n,r,i),g in p.groupby(['model','evaluation_role','physical_id'])]).to_csv(out/'SECTION_METRICS.csv',index=False)
    report='# Dated-material section-level rut-depth evaluation\n\nProvisional ACUB, ages 2–20, one-year horizon. Targets: section-balanced MAE ≤2 mm, RMSE ≤3 mm, 10% improvement over development-selected empirical control. No target-road rut measurements are predictors.\n\n'+counts.to_markdown()+'\n\n'+metrics.to_markdown(index=False)+'\n\n```json\n'+json.dumps(result,indent=2)+'\n```\n\nDated raw material tests are restricted to before origin minus one year; this is an assumed reporting allowance. Historical source release dates remain unqualified. Future intervention counts are not eligibility filters. This is conditional retrospective prediction, not demonstrated forecast-origin-valid engineering performance. Physical sections are entirely excluded from fitting according to their frozen roles, but prior project inspection prevents an untouched-validation claim. Age/class/thresholds were not changed after scoring. All exclusions and source hashes retained.\n'
    (H/'DATED_REPORT.md').write_text(report);print(report)
if __name__=='__main__':main()
