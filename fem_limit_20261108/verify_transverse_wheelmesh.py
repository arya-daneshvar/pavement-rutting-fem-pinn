import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import json,hashlib
import numpy as np
import transverse_fourier_nocycle as old
import transverse_fourier_wheelmesh as new
from types import SimpleNamespace
class ReferenceModel(old.Model):
    __init__=new.Model.__init__
old=SimpleNamespace(Model=ReferenceModel,constitutive=old.constitutive)
P=Path(__file__).resolve().parent
out=P/'transverse_wheelmesh_equivalence_001';out.mkdir(exist_ok=False)
rows=[]
E=np.array([9884,13997,15922,18112,19500,100,80])*1e6
for mode in [0,1]:
    records=[]
    for module in [old,new]:
        m=module.Model(0,12,8,k=2*np.pi*mode/152.4);C=module.constitutive(E)
        op=m.operator(C);_,gp,w=m.gp_fields(np.zeros(m.nd,complex))
        p=np.zeros((len(m.e),9,6),complex);p[:,:,2]=-.001*np.exp(-((gp[:,:,0]-1.5)/.3)**2-gp[:,:,1]/.2)*(m.layer[:,None]<5)
        p[:,:,3]=1j*.1*p[:,:,2]
        r=m.solve(op,m.load(),p)
        records.append((r,op['K'].data.nbytes+op['K'].indices.nbytes+op['K'].indptr.nbytes))
    a,b=records
    errors={key:float(np.linalg.norm(a[0][key]-b[0][key])/max(np.linalg.norm(a[0][key]),1e-20)) for key in ['u','strain','stress']}
    rows.append(dict(mode=mode,relative_errors=errors,old_sparse_bytes=a[1],compact_sparse_bytes=b[1],checks=b[0]['checks'],passed=max(errors.values())<1e-7 and max(b[0]['checks'].values())<1e-8))
d=dict(passed=all(r['passed'] for r in rows),cases=rows,source_sha256={f:hashlib.sha256((P/f).read_bytes()).hexdigest() for f in ['transverse_fourier_wheelmesh.py','transverse_fourier_nocycle.py']})
(out/'VERIFICATION.json').write_text(json.dumps(d,indent=2));print(json.dumps(d,indent=2))
assert d['passed']
