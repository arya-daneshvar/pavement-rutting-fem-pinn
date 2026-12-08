"""Read-only original annual-source zero/missing-value audit for eligible sites."""
from pathlib import Path
from io import StringIO
import subprocess,json,hashlib
import numpy as np
import pandas as pd
H=Path(__file__).resolve().parent;R=H.parent
def main():
 out=H/'traffic_source_001';out.mkdir(exist_ok=False)
 db=R/'01 - LTPP/SDR/SDR39 - TRAFFIC/SDR39 - Traffic.accdb';d=pd.read_csv(H/'cohort_002/ELIGIBLE_ROWS.csv');sites=set(d.physical_id);frames=[]
 for table,year,value in [('TRF_MON_EST_ESAL','YEAR_MON_EST','ANL_KESAL_LTPP_LN_YR'),('TRF_ESAL_COMPUTED','YEAR','KESAL_YEAR')]:
  text=subprocess.run(['mdb-export',str(db),table],check=True,capture_output=True,text=True).stdout
  a=pd.read_csv(StringIO(text),dtype=str);a['physical_id']=pd.to_numeric(a.STATE_CODE).astype(int).astype(str).str.zfill(2)+'_'+a.SHRP_ID.str.zfill(4)
  a=a[a.physical_id.isin(sites)].copy();a.to_csv(out/(table+'.csv'),index=False)
  frames.append(pd.DataFrame(dict(physical_id=a.physical_id,YEAR=pd.to_numeric(a[year],errors='coerce'),KESAL_YEAR=pd.to_numeric(a[value],errors='coerce'),RECORD_STATUS=a.RECORD_STATUS,source_table=table)))
 raw=pd.concat(frames,ignore_index=True);raw.to_csv(out/'SOURCE_VALUES.csv',index=False)
 yearly=raw.groupby(['physical_id','YEAR']).agg(n_records=('KESAL_YEAR','size'),n_positive=('KESAL_YEAR',lambda a:int(a.gt(0).sum())),n_zero=('KESAL_YEAR',lambda a:int(a.eq(0).sum())),n_negative=('KESAL_YEAR',lambda a:int(a.lt(0).sum())),n_missing=('KESAL_YEAR',lambda a:int(a.isna().sum()))).reset_index()
 yearly['zero_without_positive']=yearly.n_zero.gt(0)&yearly.n_positive.eq(0)
 yearly.to_csv(out/'SITE_YEAR_CLASSIFICATION.csv',index=False);rows=[]
 for _,r in d.iterrows():
  cutoff=pd.Timestamp(r.origin_date).year;g=yearly[(yearly.physical_id==r.physical_id)&(yearly.YEAR<cutoff)&(yearly.YEAR>=cutoff-5)]
  rows.append(dict(row_id=r.row_id,section_id=r.section_id,zero_source_years_in_primary_rate_window='|'.join(map(lambda y:str(int(y)),g.loc[g.zero_without_positive,'YEAR'])),n_zero_without_positive_years=int(g.zero_without_positive.sum()),n_conflicting_zero_and_positive_years=int((g.n_zero.gt(0)&g.n_positive.gt(0)).sum())))
 affected=pd.DataFrame(rows);affected.to_csv(out/'FORECAST_RATE_WINDOW_AUDIT.csv',index=False)
 result=dict(database_sha256=hashlib.sha256(db.read_bytes()).hexdigest(),eligible_sites=len(sites),source_rows=len(raw),zero_records=int(raw.KESAL_YEAR.eq(0).sum()),negative_records=int(raw.KESAL_YEAR.lt(0).sum()),missing_records=int(raw.KESAL_YEAR.isna().sum()),forecasts_with_zero_without_positive_in_rate_window=int(affected.n_zero_without_positive_years.gt(0).sum()),primary_policy='Existing extractor retains positive annual values only, preferring estimated table then computed table; absent/nonpositive years are not asserted to be zero traffic',interpretation='Recorded zero does not by itself establish no vehicle exposure; source provenance and conflicting records retained; no primary exposure, split or teacher changed')
 (out/'RESULT.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
