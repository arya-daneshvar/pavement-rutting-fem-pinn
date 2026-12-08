from pathlib import Path
import json,hashlib
import numpy as np
from transverse_fourier_condensed import Model,strain_matrix
from native_profile_operator import observe
P=Path(__file__).resolve().parent;out=P/'native_profile_operator_001';out.mkdir(exist_ok=False)
rows=[];x=np.linspace(0,3.21731,163)
for mode in [0,1,17]:
    m=Model(0,12,8,k=2*np.pi*mode/152.4)
    # Analytic polynomial integral; includes nonzero crossfall and datum.
    a,b,c=.003,-.002,.0007
    u=np.zeros(m.nd,complex);u[2::3]=a+b*m.nodes[:,0]+c*m.nodes[:,0]**2
    actual=observe(m,u,x)
    expected=-1000*c*(x*x-x*x[-1])*np.sinc(m.k*.3048/(2*np.pi))
    error=float(max(abs(actual-expected)))
    shifted=u.copy();shifted[2::3]+=.018+.012*m.nodes[:,0]
    invariance=float(max(abs(actual-observe(m,shifted,x))))
    rows.append(dict(mode=mode,analytic_box_average_endpoint_error_mm=error,affine_datum_crossfall_invariance_mm=invariance,passed=max(error,invariance)<1e-10))
m=Model(0,12,8,k=0)
rigid=[]
for component in range(3):
    uv=np.zeros((len(m.e),27),complex);uv[:,component::3]=1.
    B,_,_=strain_matrix(m.nodes[m.e], [.23,-.17],0.)
    rigid.append(float(abs(np.einsum('eia,ea->ei',B,uv)).max()))
d=dict(passed=all(r['passed'] for r in rows) and max(rigid)<1e-10,cases=rows,mode0_rigid_translation_strain_errors=rigid,measured_elevations_used=False,registration_validated=False,scope='prediction acquisition operator arithmetic only; XML/control edits remain missing',source_sha256={f:hashlib.sha256((P/f).read_bytes()).hexdigest() for f in ['native_profile_operator.py','transverse_fourier_condensed.py',Path(__file__).name]})
(out/'VERIFICATION.json').write_text(json.dumps(d,indent=2));print(json.dumps(d,indent=2));assert d['passed']
