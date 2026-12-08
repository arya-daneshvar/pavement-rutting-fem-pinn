from pathlib import Path
import pandas as pd,json
H=Path(__file__).resolve().parent;O=H/'dates_002';c=pd.read_csv(H/'audit_001/CYCLE_EVIDENCE.csv',keep_default_na=False)
raw=[]
for table in ['RHB_PMA_CONSTRUCTION','RHB_LAYER','RHB_MILL_AND_GRIND']:
 d=pd.read_csv(O/(table+'.csv'),dtype=str);d['parsed_date']=pd.to_datetime(d.DATE_COMPLETE,format='%m/%d/%y %H:%M:%S',errors='coerce')
 for _,r in d.iterrows():
  if pd.notna(r.parsed_date):raw.append(dict(section_id=r.section_id,table=table,date=r.parsed_date.strftime('%Y-%m-%d'),layer=r.get('LAYER_NO'),status=r.get('RECORD_STATUS'),material_type=r.get('MATERIAL_TYPE'),description=r.get('DESCRIPTION'),improvement_type=r.get('IMP_TYPE')))
e=pd.DataFrame(raw);e.to_csv(O/'COMPLETION_CANDIDATES.csv',index=False)
rows=[]
for r in c.itertuples():
 g=e[e.section_id.eq(r.section_id)];vals=sorted(g.date.unique());pma=sorted(g[g.table.eq('RHB_PMA_CONSTRUCTION')].date.unique());layer=sorted(g[g.table.eq('RHB_LAYER')].date.unique());mill=sorted(g[g.table.eq('RHB_MILL_AND_GRIND')].date.unique())
 rows.append(dict(section_id=r.section_id,physical_id=r.physical_id,inventory_construction_date=r.CONSTRUCTION_DATE,inventory_open_date=r.TRAFFIC_OPEN_DATE,assignment_date=r.CN_ASSIGN_DATE,pma_dates='|'.join(pma),layer_completion_dates='|'.join(layer),milling_dates='|'.join(mill),n_distinct_completion_dates=len(vals),completion_date_candidate='|'.join(vals),candidate_before_first_survey=bool(vals and vals[-1]<=r.first_date),inventory_missing=not bool(r.CONSTRUCTION_DATE),claim='recorded construction candidate; not certified zero surface or internal state'))
d=pd.DataFrame(rows);d.to_csv(O/'CYCLE_DATE_RECONCILIATION.csv',index=False)
summary=dict(cycles=len(d),cycles_with_completion_candidates=int(d.n_distinct_completion_dates.gt(0).sum()),inventory_missing_with_completion_candidates=int((d.inventory_missing&d.n_distinct_completion_dates.gt(0)).sum()),inventory_missing_with_pma_dates=int((d.inventory_missing&d.pma_dates.ne('')).sum()),cycles_with_multiple_completion_dates=int(d.n_distinct_completion_dates.gt(1).sum()),new_candidate_before_first=int((d.inventory_missing&d.candidate_before_first_survey).sum()),notes='These additional dates correct the scope of the INV_AGE-only gap; no annual-exposure or model inputs silently replaced. Milling/layer completion is not complete road replacement, opening date or zero state.')
(O/'RECONCILIATION.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
