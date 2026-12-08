import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import json,hashlib
import numpy as np
import transverse_fourier_condensed_symmetric as old
import transverse_fourier_condensed_symmetric as new
P=Path(__file__).resolve().parent
out=P/'transverse_symmetric_equivalence_001';out.mkdir(exist_ok=False)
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
    from scipy.sparse import diags
    from scipy.sparse.linalg import splu
    K=op['K'];phase=op['phase'];rhs=m.load()+m.rhs(C,p);A=K[m.free][:,m.free];scale=1/np.sqrt(A.diagonal());D=diags(scale)
    lu=splu((D@A@D).tocsc(),permc_spec='MMD_AT_PLUS_A')
    rr=phase[m.free].conj()*rhs[m.free];ref=np.zeros(m.nd,complex)
    ref[m.free]=phase[m.free]*scale*(lu.solve(scale*rr.real)+1j*lu.solve(scale*rr.imag))
    ef,_,_=m.gp_fields(ref);sf=np.einsum('eij,eqj->eqi',C[m.layer],ef-p,optimize=True)
    a=({'u':ref,'strain':ef,'stress':sf},a[1])
    errors={key:float(np.linalg.norm(a[0][key]-b[0][key])/max(np.linalg.norm(a[0][key]),1e-20)) for key in ['u','strain','stress']}
    rows.append(dict(mode=mode,relative_errors=errors,old_sparse_bytes=a[1],compact_sparse_bytes=b[1],checks=b[0]['checks'],passed=max(errors.values())<1e-7 and max(b[0]['checks'].values())<1e-8))
d=dict(passed=all(r['passed'] for r in rows),cases=rows,source_sha256={f:hashlib.sha256((P/f).read_bytes()).hexdigest() for f in ['transverse_fourier_condensed_symmetric.py',Path(__file__).name]})
(out/'VERIFICATION.json').write_text(json.dumps(d,indent=2));print(json.dumps(d,indent=2))
assert d['passed']
