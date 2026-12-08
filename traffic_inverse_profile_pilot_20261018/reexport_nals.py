from pathlib import Path
import subprocess,csv,json,time
from prepare_contract import digest
R=Path(__file__).resolve().parent.parent;O=Path(__file__).resolve().parent/'evidence';p=next((R/'01 - LTPP/SDR/SDR39 - NALS_MONTHLY_MO_TX').glob('*.accdb'))
t=time.monotonic();before=digest(p);proc=subprocess.Popen(['mdb-export',str(p),'NALS_MONTHLY_DISTRIB'],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
rows=[]
for r in csv.DictReader(proc.stdout):
 if r['STATE_CODE']=='29' and r['SHRP_ID']=='AA00':rows.append(r)
err=proc.stderr.read();assert proc.wait()==0,err
with (O/'NALS_MONTHLY_NATIVE_EXPORT.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
assert digest(p)==before
(O/'NALS_REEXPORT_AUDIT.json').write_text(json.dumps({'source_path':str(p.relative_to(R)),'sha256':before,'rows':len(rows),'seconds':time.monotonic()-t,'stderr':err,'method':'mdb-export; preserved emitted native values'},indent=2))
print(len(rows),time.monotonic()-t)
