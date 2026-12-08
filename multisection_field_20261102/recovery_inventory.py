"""Inventory local database and archive recovery leads without extracting outcomes."""
from pathlib import Path
import subprocess,zipfile,json,hashlib
import pandas as pd
H=Path(__file__).resolve().parent;R=H.parent;O=H/'recovery_001';O.mkdir(exist_ok=False)
d=pd.read_csv(H/'material_002/TST_AC07_V2_CREEP_COMP_SUM.csv');names={str(v).lower() for v in d[[c for c in d if c.startswith('CREEP_DATA_FILE')]].stack()}
rows=[];hits=[];errors=[]
for p in sorted((R/'01 - LTPP').rglob('*')):
 if not p.is_file():continue
 if p.suffix.lower() in ['.accdb','.mdb']:
  result=subprocess.run(['mdb-tables','-1',str(p)],capture_output=True,text=True)
  if result.returncode:errors.append(dict(path=str(p.relative_to(R)),error=result.stderr));continue
  for t in result.stdout.splitlines():rows.append(dict(database=str(p.relative_to(R)),table=t,recovery_lead=any(k in t.lower() for k in ['creep','repeated','permanent','triax','visc','rut','ac07','traffic','esal'])))
 elif p.suffix.lower()=='.zip':
  try:
   with zipfile.ZipFile(p) as z:
    matches=[n for n in z.namelist() if Path(n.replace('\\','/')).name.lower() in names]
    hits.append(dict(archive=str(p.relative_to(R)),members=len(z.infolist()),matching_creep_names=matches))
  except Exception as e:errors.append(dict(path=str(p.relative_to(R)),error=str(e)))
pd.DataFrame(rows).to_csv(O/'DATABASE_TABLES.csv',index=False)
(O/'ARCHIVE_SEARCH.json').write_text(json.dumps(hits,indent=2));(O/'ERRORS.json').write_text(json.dumps(errors,indent=2))
summary=dict(database_files=len({r['database'] for r in rows}),tables=len(rows),recovery_leads=sum(r['recovery_lead'] for r in rows),zip_archives=len(hits),raw_creep_archive_matches=sum(len(r['matching_creep_names']) for r in hits),errors=len(errors),scope='All local Access databases and ZIP member names under 01 - LTPP; no SQL backup restore or opaque nested archives')
(O/'SUMMARY.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
