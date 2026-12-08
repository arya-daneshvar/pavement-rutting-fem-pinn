from pathlib import Path
from io import StringIO
import subprocess,json,hashlib
import pandas as pd
H=Path(__file__).resolve().parent;R=H.parent;O=H/'dates_002';O.mkdir(exist_ok=False)
sites=set(pd.read_csv(H/'audit_001/TARGETS.csv').physical_id);summary=[];dates=[];sources={}
plan={'SDR39 - INVENTORY/Inventory.accdb':['INV_MAJOR_IMP','INV_PMA_CONSTRUCTION','INV_GENERAL'], 'SDR39 - MAINT_REHAB/Maint_Rehab.accdb':['MNT_HIST','RHB_PMA_CONSTRUCTION','RHB_LAYER','RHB_MILL_AND_GRIND'], 'SDR39 - SPECIFIC_PAVEMENT_STUDIES/Specific_Pavement_Studies.accdb':['PROJECT_HIST_AGE','PROJECT_MAJOR_IMP','CONSTRUCTION_EVENTS','AC_PLACEMENT','SECTION_CONST_LAYER','SPS_GPS_LINK']}
for db,tables in plan.items():
 p=R/'01 - LTPP/SDR'/db;sources[str(p.relative_to(R))]=hashlib.sha256(p.read_bytes()).hexdigest()
 for table in tables:
  text=subprocess.run(['mdb-export',str(p),table],check=True,capture_output=True,text=True).stdout;d=pd.read_csv(StringIO(text),dtype=str)
  if {'STATE_CODE','SHRP_ID'}<=set(d):
   d['physical_id']=pd.to_numeric(d.STATE_CODE,errors='coerce').astype('Int64').astype(str).str.zfill(2)+'_'+d.SHRP_ID.str.zfill(4);d=d[d.physical_id.isin(sites)].copy()
  else:d=d.iloc[:0].copy()
  if 'CONSTRUCTION_NO' in d:d['section_id']=d.physical_id+'_CN'+pd.to_numeric(d.CONSTRUCTION_NO,errors='coerce').astype('Int64').astype(str)
  d.to_csv(O/(table+'.csv'),index=False);datecols=[c for c in d if 'DATE' in c or 'YEAR' in c];summary.append(dict(table=table,rows=len(d),columns=list(d),date_columns=datecols))
  for i,row in d.iterrows():
   for c in datecols:
    if pd.notna(row[c]):dates.append(dict(table=table,source_row=i,physical_id=row.get('physical_id'),section_id=row.get('section_id'),field=c,raw_value=row[c],status='recorded date candidate; event meaning/reset and cycle correspondence require interpretation'))
(O/'DATE_CANDIDATES.csv').write_text(pd.DataFrame(dates).to_csv(index=False));(O/'SUMMARY.json').write_text(json.dumps(dict(sources=sources,tables=summary),indent=2))
for x in summary:print(x['table'],x['rows'],x['date_columns'])
