"""Read-only local evidence recovery. Never substitutes assignment dates for resets."""
from pathlib import Path
from io import StringIO
import subprocess,json,hashlib,sys
import pandas as pd
import numpy as np
R=Path(__file__).resolve().parents[1]; H=Path(__file__).resolve().parent
S=R/'02 - First test/data/interim'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 out=H/(sys.argv[1] if len(sys.argv)>1 else 'audit_001');out.mkdir(exist_ok=False)
 sources={}
 def read(p):
  sources[str(p.relative_to(R))]=sha(p);return pd.read_csv(p,dtype={'SHRP_ID':str})
 def export(folder,db,table):
  p=R/'01 - LTPP/SDR'/folder/db;sources[str(p.relative_to(R))]=sha(p)
  text=subprocess.run(['mdb-export',str(p),table],check=True,capture_output=True,text=True).stdout
  d=pd.read_csv(StringIO(text),dtype=str);d.to_csv(out/(table+'.csv'),index=False)
  sources[str(p.relative_to(R))+'::'+table]=dict(export_sha256=sha(out/(table+'.csv')),rows=len(d));return d
 def ids(d):
  d=d.copy();d['physical_id']=pd.to_numeric(d.STATE_CODE).astype(int).astype(str).str.zfill(2)+'_'+d.SHRP_ID.str.zfill(4)
  if 'CONSTRUCTION_NO' in d:d['section_id']=d.physical_id+'_CN'+pd.to_numeric(d.CONSTRUCTION_NO).astype('Int64').astype(str)
  return d
 o=ids(read(S/'rutting_observations_all_gps1.csv'));o=o[o.valid_observation.astype(str).str.lower().eq('true')].copy()
 assert np.allclose(o.MAX_MEAN_DEPTH_WIRE_REF,np.maximum(o.LLH_DEPTH_WIRE_REF_MEAN,o.RLH_DEPTH_WIRE_REF_MEAN),rtol=0,atol=1e-12)
 assert not o.duplicated(['section_id','SURVEY_DATE']).any(), 'Define repeat-run side aggregation before accepting duplicate dates'
 o['Y_mm']=np.maximum(o.LLH_DEPTH_WIRE_REF_MEAN,o.RLH_DEPTH_WIRE_REF_MEAN)
 o.to_csv(out/'TARGETS.csv',index=False)
 age=ids(export('SDR39 - INVENTORY','Inventory.accdb','INV_AGE'))
 exp=ids(export('SDR39 - ADMINISTRATION','Administration.accdb','EXPERIMENT_SECTION'))
 events=pd.concat([ids(export('SDR39 - MAINT_REHAB','Maint_Rehab.accdb',t)).assign(event_table=t) for t in ['MNT_IMP','RHB_IMP']],ignore_index=True)
 sites=set(o.physical_id);events=events[events.physical_id.isin(sites)];events.to_csv(out/'COHORT_EVENTS.csv',index=False)
 layers=read(S/'gps1_section_layers.csv');c=read(S/'gps1_candidate_cycles.csv').set_index('section_id')
 tr=ids(read(S/'traffic_annual.csv'));cl=ids(read(S/'climate_annual.csv'))
 read(R/'brute_force_rutting_20261017/dataset.csv')
 records=[]
 for sid,g in o.groupby('section_id'):
  site=g.physical_id.iloc[0];a=age[age.section_id.eq(sid)];e=exp[exp.section_id.eq(sid)];v=c.loc[sid]
  dates={}
  for key,frame in [('CONSTRUCTION_DATE',a),('TRAFFIC_OPEN_DATE',a),('CN_ASSIGN_DATE',e)]:
   vals=pd.to_datetime(frame[key],format='%m/%d/%y %H:%M:%S',errors='coerce').dropna().dt.strftime('%Y-%m-%d').unique()
   dates[key]='|'.join(sorted(vals))
  first=pd.to_datetime(g.SURVEY_DATE).min();last=pd.to_datetime(g.SURVEY_DATE).max()
  t=tr[tr.physical_id.eq(site)];q=cl[cl.physical_id.eq(site)]
  starts=[pd.Timestamp(dates[k]) for k in ['CONSTRUCTION_DATE','TRAFFIC_OPEN_DATE'] if dates[k] and '|' not in dates[k]]
  start=min(starts) if starts else None
  years=set(range(start.year,last.year+1)) if start is not None and start<=last else set()
  ty=set(pd.to_numeric(t.YEAR,errors='coerce').dropna().astype(int));cy=set(pd.to_numeric(q.YEAR,errors='coerce').dropna().astype(int))
  ev=events[events.physical_id.eq(site)].copy();ed=pd.to_datetime(ev.IMP_DATE,format='%m/%d/%y %H:%M:%S',errors='coerce')
  rec=dict(section_id=sid,physical_id=site,n_observations=len(g),first_date=str(first.date()),last_date=str(last.date()),**dates,
   reset_status='unqualified: dates are records, not evidence of zero permanent state',date_conflict=any('|' in x for x in dates.values()),
   construction_after_first=bool(starts and min(starts)>first),traffic_years=len(ty),climate_years=len(cy),
   traffic_missing_years_since_recorded_start='|'.join(map(str,sorted(years-ty))) if years else 'unknown reset interval',
   climate_missing_years_since_recorded_start='|'.join(map(str,sorted(years-cy))) if years else 'unknown reset interval',
   events_during_surveys=int(((ed>=first)&(ed<=last)).sum()),events_missing_date=int(ed.isna().sum()),
   ac_thickness_mm=v.ac_thickness_mm,base_thickness_mm=v.base_thickness_mm,n_layer_records=int(layers.section_id.eq(sid).sum()),
   ac_lab_measured_fraction=v.E_ac_lab_measured_fraction,qualified_permanent_law=False,qualified_traffic_history=False,field_teacher_eligible=False)
  records.append(rec)
 ledger=pd.DataFrame(records);ledger.to_csv(out/'CYCLE_EVIDENCE.csv',index=False)
 # Identifier-only deterministic partition; all cycles at a physical site stay together.
 rank=sorted(sites,key=lambda s:hashlib.sha256(('LTPP-20261102-v1:'+s).encode()).hexdigest())
 roles={s:('section_holdout' if i<round(.2*len(rank)) else 'development' if i<round(.4*len(rank)) else 'training') for i,s in enumerate(rank)}
 split=o[['physical_id','section_id','SURVEY_DATE']].copy();split['section_role']=split.physical_id.map(roles)
 latest=o.groupby('physical_id').SURVEY_DATE.max();counts=o.groupby('physical_id').SURVEY_DATE.nunique()
 split['later_date']=split.apply(lambda r:counts[r.physical_id]>1 and r.SURVEY_DATE==latest[r.physical_id],axis=1)
 split['evaluation_role']=np.where(split.section_role.eq('training')&split.later_date,'training_site_later',split.section_role)
 split.to_csv(out/'SPLITS.csv',index=False)
 protocol=dict(split='identifier hash; 60/20/20 physical sites; all cycles together',temporal='latest date at each repeat-survey physical site is separately marked; never fit on training_site_later',exposure='all observations are previously inspected project data, retrospective internal evaluation only',targets='published station-mean LLH/RLH followed by maximum; original station records not independently reaggregated here',inputs='no rut measurements or measured initial-profile inputs',FEM='not authorized by evidence until traffic, reset, constitutive and numerical gates pass',sources=sources)
 (out/'PROVENANCE.json').write_text(json.dumps(protocol,indent=2))
 summary=dict(observations=len(o),sections=len(sites),cycles=len(ledger),recorded_construction_cycles=int(ledger.CONSTRUCTION_DATE.ne('').sum()),recorded_traffic_open_cycles=int(ledger.TRAFFIC_OPEN_DATE.ne('').sum()),assignment_cycles=int(ledger.CN_ASSIGN_DATE.ne('').sum()),cycles_with_events=int(ledger.events_during_surveys.gt(0).sum()),date_conflicts=int(ledger.date_conflict.sum()),eligible_teachers=0)
 (out/'COUNTS.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
if __name__=='__main__': main()
