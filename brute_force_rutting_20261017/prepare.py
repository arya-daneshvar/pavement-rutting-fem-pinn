from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parent; S=R.parent/'02 - First test/data/interim'
STATIC=['ac_thickness_mm','base_thickness_mm','n_layers','air_voids_pct','E_ac_ref_MPa','E_base_MPa','E_subgrade_MPa','subgrade_PI','nu_base','nu_subgrade']
CLIMATE=['MEAN_ANN_TEMP_AVG','MAX_ANN_TEMP_AVG','DAYS_ABOVE_32_C_YR','DAYS_BELOW_0_C_YR','FREEZE_INDEX_YR','FREEZE_THAW_YR']

def prepare():
    o=pd.read_csv(S/'rutting_observations_all_gps1.csv'); c=pd.read_csv(S/'gps1_candidate_cycles.csv')
    tr=pd.read_csv(S/'traffic_annual.csv',dtype={'SHRP_ID':str}); cl=pd.read_csv(S/'climate_annual.csv',dtype={'SHRP_ID':str})
    for f in [o,c,tr,cl]: f['site']=f.STATE_CODE.astype(str).str.zfill(2)+'_'+f.SHRP_ID.astype(str).str.zfill(4)
    o=o[o.valid_observation & o.MAX_MEAN_DEPTH_WIRE_REF.ge(0)].copy()
    o['SURVEY_DATE']=pd.to_datetime(o.SURVEY_DATE)
    # Average repeat runs at the same survey date: one label per cycle/date.
    d=o.groupby(['section_id','SURVEY_DATE'],as_index=False).agg(target_mm=('MAX_MEAN_DEPTH_WIRE_REF','mean'),site=('site','first'),CONSTRUCTION_DATE=('CONSTRUCTION_DATE','first'),TRAFFIC_OPEN_DATE=('TRAFFIC_OPEN_DATE','first'),CN_ASSIGN_DATE=('CN_ASSIGN_DATE','first'))
    c=c.set_index('section_id'); rows=[]
    tb={k:g for k,g in tr.groupby('site')}; cb={k:g for k,g in cl.groupby('site')}
    for _,v in d.iterrows():
        # A one-year advance forecast; only complete calendar years before origin can drive features.
        origin=v.SURVEY_DATE-pd.DateOffset(years=1); cutoff=origin.year
        row=dict(row_id=f'{v.section_id}__{v.SURVEY_DATE.date()}',section_id=v.section_id,physical_id=v.site,target_date=str(v.SURVEY_DATE.date()),origin_date=str(origin.date()),target_mm=v.target_mm)
        for label,field in [('age_years','CONSTRUCTION_DATE'),('traffic_age_years','TRAFFIC_OPEN_DATE'),('cycle_age_years','CN_ASSIGN_DATE')]:
            date=pd.to_datetime(v[field],errors='coerce'); age=(v.SURVEY_DATE-date).days/365.25 if pd.notna(date) else np.nan
            row[label]=age if age>=0 else np.nan
        row['forecast_horizon_years']=(v.SURVEY_DATE-origin).days/365.25
        row['season_sin']=np.sin(2*np.pi*v.SURVEY_DATE.dayofyear/365.25);row['season_cos']=np.cos(2*np.pi*v.SURVEY_DATE.dayofyear/365.25)
        for col in STATIC:
            val=c.loc[v.section_id,col]
            if col.startswith('E_') and bool(c.loc[v.section_id,col+'_estimated']): val=np.nan
            row[col]=val
        row['region']=int(v.site.split('_')[0])
        t=tb.get(v.site,pd.DataFrame(columns=['YEAR','KESAL_YEAR'])); t=t[(t.YEAR<cutoff)&(t.YEAR>=cutoff-5)]
        row['historical_annual_kesal']=pd.to_numeric(t.KESAL_YEAR,errors='coerce').median(); row['traffic_history_years']=t.YEAR.nunique()
        row['projected_lifetime_kesal']=row['historical_annual_kesal']*row['age_years']
        q=cb.get(v.site,pd.DataFrame(columns=['YEAR']+CLIMATE));q=q[(q.YEAR<cutoff)&(q.YEAR>=cutoff-10)]
        for col in CLIMATE: row['historical_'+col]=pd.to_numeric(q[col],errors='coerce').mean()
        row['climate_history_years']=q.YEAR.nunique(); rows.append(row)
    d=pd.DataFrame(rows); features=[c for c in d if c not in ['row_id','section_id','physical_id','target_date','origin_date','target_mm']]
    assert not any('rut' in c or 'anchor' in c for c in features)
    d.to_csv(R/'dataset.csv',index=False)
    (R/'features.json').write_text(json.dumps(features,indent=2))
    lineage={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [S/'rutting_observations_all_gps1.csv',S/'gps1_candidate_cycles.csv',S/'traffic_annual.csv',S/'climate_annual.csv']}
    (R/'data_contract.json').write_text(json.dumps(dict(source_hashes=lineage,rows=len(d),physical_sections=d.physical_id.nunique(),target='published summary MAX_MEAN_DEPTH_WIRE_REF, repeat-run average, mm',features=features,exclusions='No prior rut, surface profiles, FEM outputs, section IDs, target-survey device, survey outcome metadata, future climate or traffic',forecast='one year ahead; history uses complete years strictly before origin year',limitations=['Static material summaries are retrospective; measurement availability dates unverified','Age unknown values remain missing, not replaced by first rut survey','Lifetime traffic is a scenario approximation: recent historical annual traffic times age','Climate and traffic missing values imputed within training only','Existing source cohort has prior exposure; reserved split is within-run confirmation only']),indent=2))
    print('Prepared',len(d),'rows;',d.physical_id.nunique(),'physical sections;',len(features),'features',flush=True)
if __name__=='__main__': prepare()
