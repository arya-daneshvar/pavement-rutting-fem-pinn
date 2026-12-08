"""Input-only cohort selection under frozen physical-section roles."""
from pathlib import Path
import json,hashlib,sys
import numpy as np
import pandas as pd
H=Path(__file__).resolve().parent;R=H.parent
def main():
 out=H/(sys.argv[1] if len(sys.argv)>1 else 'cohort_001');out.mkdir(exist_ok=False)
 sources=[R/'brute_force_rutting_20261017/dataset.csv',R/'multisection_field_20261102/audit_001/CYCLE_EVIDENCE.csv',R/'multisection_field_20261102/audit_001/SPLITS.csv']
 d=pd.read_csv(sources[0]);c=pd.read_csv(sources[1]);s=pd.read_csv(sources[2])
 d=d.merge(c[['section_id','CONSTRUCTION_DATE','TRAFFIC_OPEN_DATE','date_conflict','construction_after_first','events_during_surveys']],on='section_id',validate='many_to_one').merge(s,left_on=['section_id','physical_id','target_date'],right_on=['section_id','physical_id','SURVEY_DATE'],validate='one_to_one')
 # v2 permits published-extractor engineering estimates, with explicit flags.
 if '--estimated' in sys.argv:
  p=R/'02 - First test/data/interim/gps1_candidate_cycles.csv';sources.append(p)
  props=pd.read_csv(p).set_index('section_id')
  for k in ['E_ac_ref_MPa','E_base_MPa','E_subgrade_MPa']:
   d[k+'_engineering_estimate']=d[k].isna()
   d[k]=d[k].fillna(d.section_id.map(props[k]))
 start=pd.to_datetime(d.CONSTRUCTION_DATE,errors='coerce');opening=pd.to_datetime(d.TRAFFIC_OPEN_DATE,errors='coerce')
 d['assumed_traffic_start']=pd.concat([start,opening],axis=1).max(axis=1)
 reasons=[]
 needed=['ac_thickness_mm','base_thickness_mm','E_ac_ref_MPa','E_base_MPa','E_subgrade_MPa','historical_annual_kesal']
 for i,r in d.iterrows():
  reason=[]
  if pd.isna(start[i]):reason.append('no unambiguous recorded construction date')
  if r.date_conflict or r.construction_after_first:reason.append('date conflict or construction after first survey')
  if pd.notna(start[i]) and start[i]>=pd.Timestamp(r.origin_date):reason.append('construction not before forecast origin')
  if any(pd.isna(r[k]) or r[k]<=0 for k in needed):reason.append('missing/nonpositive geometry stiffness or pre-origin traffic')
  if pd.isna(r.historical_MEAN_ANN_TEMP_AVG):reason.append('missing pre-origin climate')
  if r.events_during_surveys>0:reason.append('recorded intervention in survey window')
  reasons.append('|'.join(reason))
 d['exclusion_reason']=reasons;d['eligible']=d.exclusion_reason.eq('')
 years=(pd.to_datetime(d.target_date)-d.assumed_traffic_start).dt.total_seconds()/(365.25*86400)
 d['assumed_N']=1000*d.historical_annual_kesal*years
 d['assumed_T_F']=(d.historical_MEAN_ANN_TEMP_AVG+20)*1.8+32
 d.to_csv(out/'ALL_ROWS.csv',index=False);e=d[d.eligible].copy();e.to_csv(out/'ELIGIBLE_ROWS.csv',index=False)
 counts=e.groupby('evaluation_role').agg(rows=('row_id','size'),physical_sections=('physical_id','nunique'),cycles=('section_id','nunique'))
 counts.to_csv(out/'COUNTS.csv')
 e.groupby('evaluation_role')[needed+['assumed_N','assumed_T_F']].agg(['min','max']).to_csv(out/'INPUT_ENVELOPE.csv')
 (out/'PROVENANCE.json').write_text(json.dumps(dict(sources={str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},selection='input-only no outcome thresholds; original roles unchanged',assumed='zero surface/state at construction; stationary annual traffic backcast/projection; air+20C pavement proxy',rows=len(e)),indent=2))
 print(counts.to_string());print('eligible',len(e))
if __name__=='__main__':main()
