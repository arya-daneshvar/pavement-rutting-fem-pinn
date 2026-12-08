"""Field-by-field evidence classification; no outcome-based selection."""
from pathlib import Path
import json,hashlib
import pandas as pd
H=Path(__file__).resolve().parent;R=H.parent
def main():
 out=H/'evidence_001';out.mkdir(exist_ok=False)
 source=R/'02 - First test/data/interim/gps1_candidate_cycles.csv';props=pd.read_csv(source).set_index('section_id')
 d=pd.read_csv(H/'cohort_002/ELIGIBLE_ROWS.csv');rows=[]
 for _,r in d.iterrows():
  p=props.loc[r.section_id]
  for k in ['E_ac_ref_MPa','E_base_MPa','E_subgrade_MPa']:
   estimated=bool(r[k+'_engineering_estimate']);raw=p[k+'_raw'];used=r[k]
   classification='assumed engineering default' if estimated else ('derived non-laboratory E-star summary' if k=='E_ac_ref_MPa' and p.E_ac_lab_measured_fraction==0 else 'derived source summary; measurement status not independently established here')
   rows.append(dict(row_id=r.row_id,section_id=r.section_id,field=k,value=used,units='MPa',evidence_class=classification,source_table='ANALYSIS_TST_AC_ESTAR' if k=='E_ac_ref_MPa' else 'ANALYSIS_TST_UNBOUND',source_value_before_clipping=raw,clipped=bool(raw!=used),lab_measured_fraction=p.E_ac_lab_measured_fraction if k=='E_ac_ref_MPa' else None,availability_at_origin='unqualified retrospective static input',derivation='nearest 21C/10Hz row per layer then section median; kPa/1000' if k=='E_ac_ref_MPa' else 'section/layer-type median; ksi*6.894757'))
  for k in ['ac_thickness_mm','base_thickness_mm']:
   rows.append(dict(row_id=r.row_id,section_id=r.section_id,field=k,value=r[k],units='mm',evidence_class='derived recorded layer thickness',source_table='SECTION_LAYER_STRUCTURE',availability_at_origin='unqualified retrospective static input',derivation='representative layer thickness inches*25.4, summed by layer type'))
  for k,unit,cls in [('historical_annual_kesal','thousand equivalent axles/year','derived median from source records in five complete pre-origin years'),('historical_MEAN_ANN_TEMP_AVG','C','derived average of source climate records in ten complete pre-origin years'),('assumed_N','equivalent 80kN axles','assumed stationary backcast/projection from recorded traffic start'),('assumed_T_F','F','assumed pavement=historical mean air+20C, converted to Fahrenheit')]:
   rows.append(dict(row_id=r.row_id,section_id=r.section_id,field=k,value=r[k],units=unit,evidence_class=cls,availability_at_origin='pre-origin source window; forecast duration known',derivation='see PROTOCOL.md and original brute_force_rutting_20261017/prepare.py'))
 pd.DataFrame(rows).to_csv(out/'INPUT_EVIDENCE.csv',index=False)
 files=[source,R/'02 - First test/src/extract_ltpp.py',R/'brute_force_rutting_20261017/prepare.py',H/'evidence.py']
 (out/'PROVENANCE.json').write_text(json.dumps(dict(sources={str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},status='measurement labels are retained where actually documented; database presence alone is not a measurement claim',limitations='unit conversions and aggregation inherited from audited extractor; static material source acquisition dates not qualified'),indent=2))
 print('evidence rows',len(rows))
if __name__=='__main__':main()
