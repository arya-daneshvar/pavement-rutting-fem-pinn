"""Verify strain/field/observer low-part paths below one high-part ULP."""
from pathlib import Path
import json,hashlib
import numpy as np
from transverse_fourier_split_state import Model,constitutive
from native_profile_split_state import observe
P=Path(__file__).resolve().parent;O=P/'split_kinematics_002';O.mkdir(exist_ok=False)
m=Model(0,12,8,k=0);high=np.zeros(m.nd,complex);high[2::3]=1.+1j;low=np.zeros_like(high);c=(1+.4j)*1e-20;low[2::3]=c*m.nodes[:,0]**2
strain,coords,w=m.gp_fields(high,low);expected=np.zeros_like(strain);expected[:,:,5]=2*c*coords[:,:,0]
relative=float(np.linalg.norm(strain-expected)/np.linalg.norm(expected))
points=np.array([[.27,.02],[.81,.071],[1.42,.15],[2.47,.29],[3.17,.8]])
fields=m.fields(dict(u=high,u_low=low),points,constitutive(np.full(7,1e8)))
point_expected=np.zeros((len(points),6),complex);point_expected[:,5]=2*c*points[:,0]
point_error=float(np.linalg.norm(fields[:,3:9]-point_expected)/np.linalg.norm(point_expected))
x=np.linspace(0,3.3,166)
# Observer output is rounded double precision; isolate the low contribution to
# test that the path is preserved rather than masking it behind a huge datum.
observed=observe(m,np.zeros_like(high),x,u_low=low);target=-1000*c*(x*x-x*x[-1])
observer_error=float(np.linalg.norm(observed-target)/np.linalg.norm(target))
merged,_coords,_w=m.gp_fields(high+low);merged_loses_signal=bool(np.linalg.norm(merged)==0.)
passed=max(relative,point_error,observer_error)<1e-11 and merged_loses_signal
result=dict(passed=bool(passed),gauss_strain_relative_error=relative,material_point_strain_relative_error=point_error,isolated_low_observer_relative_error=observer_error,merged_double_loses_sub_ULP_strain=merged_loses_signal,scope='analytic complex quadratic low displacement plus rigid high datum; not field validation',source_sha256={f:hashlib.sha256((P/f).read_bytes()).hexdigest() for f in ['transverse_fourier_split_state.py','native_profile_split_state.py',Path(__file__).name]})
(O/'VERIFICATION.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2));assert passed
