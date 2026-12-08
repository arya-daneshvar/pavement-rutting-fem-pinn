from pathlib import Path
from io import StringIO
import subprocess,json,hashlib,sys
import pandas as pd
H=Path(__file__).resolve().parent;R=H.parent
out=H/(sys.argv[1] if len(sys.argv)>1 else 'material_002');out.mkdir(exist_ok=False)
links=set()
p=R/'01 - LTPP/SDR/SDR39 - MATERIAL_TEST/Material_Test.accdb'
tables=subprocess.run(['mdb-tables','-1',str(p)],capture_output=True,text=True,check=True).stdout.splitlines()
(out/'TABLES.txt').write_text('\n'.join(tables))
sites=set(pd.read_csv(H/'audit_001/TARGETS.csv').physical_id)
summary=[]
for t in ['ANALYSIS_TST_AC_CREEP_COMP','ANALYSIS_TST_AC_CRCOM_SUPPORT','TST_AC07_V2_CREEP_COMP_SUM','ANALYSIS_TST_AC_ESTAR','ANALYSIS_TST_UNBOUND','TST_ESTAR_VISC_INPUT','TST_ESTAR_VISC_MODEL_COEFF']:
 text=subprocess.run(['mdb-export',str(p),t],capture_output=True,text=True,check=True).stdout
 d=pd.read_csv(StringIO(text),dtype=str)
 if {'STATE_CODE','SHRP_ID'}<=set(d):
  d['physical_id']=pd.to_numeric(d.STATE_CODE,errors='coerce').astype('Int64').astype(str).str.zfill(2)+'_'+d.SHRP_ID.str.zfill(4)
  cohort=d[d.physical_id.isin(sites)].copy()
 elif 'ESTAR_LINK' in d:cohort=d[d.ESTAR_LINK.isin(links)].copy()
 else:cohort=d.iloc[:0]
 if t=='ANALYSIS_TST_AC_ESTAR':links=set(cohort.ESTAR_LINK.dropna())
 cohort.to_csv(out/(t+'.csv'),index=False)
 summary.append(dict(table=t,total_rows=len(d),cohort_rows=len(cohort),cohort_sites=int(cohort.physical_id.nunique()) if 'physical_id' in cohort else 0,columns=list(d.columns)))
(out/'SUMMARY.json').write_text(json.dumps(dict(source=str(p.relative_to(R)),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),tables=summary),indent=2))
for x in summary:print(x['table'],x['total_rows'],x['cohort_rows'],x['columns'])
