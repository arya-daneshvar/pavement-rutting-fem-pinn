"""Revalidate recovered cycle dates against original annual traffic, without changing splits."""
from pathlib import Path
from io import StringIO
import subprocess,json,hashlib
import pandas as pd
H=Path(__file__).resolve().parent;R=H.parent;O=H/'gate_audit_002';O.mkdir(exist_ok=False)
d=pd.read_csv(H/'dates_002/CYCLE_DATE_RECONCILIATION.csv');new=d[d.inventory_missing & d.n_distinct_completion_dates.gt(0)].copy();sites=set(new.physical_id)
p=R/'01 - LTPP/SDR/SDR39 - TRAFFIC/SDR39 - Traffic.accdb';summ=[];frames=[]
for table in ['TRF_MON_EST_ESAL','TRF_ESAL_COMPUTED']:
 text=subprocess.run(['mdb-export',str(p),table],capture_output=True,text=True,check=True).stdout
 t=pd.read_csv(StringIO(text),dtype=str);t['physical_id']=pd.to_numeric(t.STATE_CODE).astype(int).astype(str).str.zfill(2)+'_'+t.SHRP_ID.str.zfill(4)
 t=t[t.physical_id.isin(sites)].copy();t.to_csv(O/(table+'.csv'),index=False);t['source_table']=table
 if table=='TRF_MON_EST_ESAL':t=t.rename(columns={'YEAR_MON_EST':'YEAR','ANL_KESAL_LTPP_LN_YR':'KESAL_YEAR'})
 frames.append(t);summ.append(dict(table=table,cohort_rows=len(t),columns=list(t)))
raw=pd.concat(frames,ignore_index=True);s=pd.read_csv(H/'audit_001/SPLITS.csv');c=pd.read_csv(H/'audit_001/CYCLE_EVIDENCE.csv');rows=[]
for x in new.itertuples():
 r=c[c.section_id.eq(x.section_id)].iloc[0];g=raw[raw.physical_id.eq(x.physical_id)]
 years=set(range(pd.Timestamp(x.completion_date_candidate).year,pd.Timestamp(r.last_date).year+1))
 vals=pd.to_numeric(g.KESAL_YEAR,errors='coerce');known=set(pd.to_numeric(g.loc[vals.gt(0),'YEAR']).astype(int));any_records=set(pd.to_numeric(g.YEAR).astype(int))
 rows.append(dict(section_id=x.section_id,physical_id=x.physical_id,role=s[s.section_id.eq(x.section_id)].section_role.iloc[0],start_candidate=x.completion_date_candidate,last_date=r.last_date,missing_positive_annual_exposure_years='|'.join(map(str,sorted(years-known))),years_without_any_raw_record='|'.join(map(str,sorted(years-any_records))),annual_coverage_candidate=not bool(years-known),qualified_field_teacher=False,reason='Completion dates alone do not qualify zero state, axle/rest/thermal forcing, constitutive law or scalar numerical gates'))
q=pd.DataFrame(rows);q.to_csv(O/'RECOVERED_CYCLE_TRAFFIC.csv',index=False)
summary=dict(traffic_source=str(p.relative_to(R)),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),tables=summ,recovered_cycles=len(q),additional_annual_coverage_candidates=int(q.annual_coverage_candidate.sum()),new_annual_coverage_holdout_candidates=int((q.annual_coverage_candidate&q.role.eq('section_holdout')).sum()),field_teacher_qualified=False)
(O/'RESULT.json').write_text(json.dumps(summary,indent=2));print(q.to_string(index=False))
# Verify every existing delivered snapshot before making the final disposition.
for filename in ['MANIFEST.json','CONTINUATION_MANIFEST.json']:
 manifest=json.loads((H/filename).read_text());assert all(hashlib.sha256((H/path).read_bytes()).hexdigest()==digest for path,digest in manifest.items()),filename
(O/'PRESERVATION.json').write_text(json.dumps(dict(original_and_continuation_snapshot_hashes_unchanged=True,traffic_source_hash_unchanged=hashlib.sha256(p.read_bytes()).hexdigest()==summary['sha256']),indent=2))
