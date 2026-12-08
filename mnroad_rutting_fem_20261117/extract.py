"""Read-only, reproducible MDB Tools extraction of the requested MnROAD release."""
from pathlib import Path
import subprocess, hashlib, json, io
import pandas as pd

OUT = Path(__file__).resolve().parent
SOURCE = OUT.parent / '01 - LTPP/MnROAD_Complete_Data/MnROAD_Complete_Data_2026'
DB = SOURCE / 'MnROAD_2026.accdb 2'
TABLES = ['MNR_DD','MNR_TD','SECTIONS_MV','SECTION_LANE_LAYERS_MV',
 'SECTION_TIMELINE_MV','SECTION_TRAFFIC_ESAL_MV','TRAFFIC_MV',
 'FIELD_RUTTING_MV','FIELD_RUTTING_ALPS_MV','FIELD_RUTTING_VAN_MV',
 'MAT_HMA_DYNAMIC_MODULUS_TST_MV','MAT_HMA_REPEATED_PERM_DEFRM_MV',
 'MAT_HMA_TRIAXIAL_STATIC_CREEP_MV','MAT_HMA_FLOW_NUMBER_TEST_MV',
 'MAT_AGG_RESILIENT_MODULUS_MV','MAT_HMA_CORE_TEST_MV']

def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024), b''): h.update(b)
 return h.hexdigest()

def main():
 raw=OUT/'raw';raw.mkdir(exist_ok=True)
 records=[]
 for t in TABLES:
  p=raw/(t+'.csv')
  if not p.exists():
   with p.open('wb') as f: subprocess.run(['mdb-export',str(DB),t],stdout=f,check=True)
  df=pd.read_csv(p,low_memory=False)
  records.append(dict(table=t,rows=len(df),columns=list(df),sha256=digest(p)))
 manifest=dict(source_path=str(DB),source_sha256=digest(DB),mdb_version=subprocess.run(['mdb-ver',str(DB)],capture_output=True,text=True).stdout.strip(),tables=records)
 (OUT/'SOURCE_MANIFEST.json').write_text(json.dumps(manifest,indent=2))
 print(json.dumps([{k:r[k] for k in ['table','rows']} for r in records],indent=2))

if __name__=='__main__':main()
