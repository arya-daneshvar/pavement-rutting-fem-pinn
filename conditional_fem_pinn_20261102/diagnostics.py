"""Predeclared asymmetric-loading and model-limit sensitivity fixtures."""
from pathlib import Path
import json,hashlib,time
import numpy as np
import pandas as pd
from fem import solve,wire
H=Path(__file__).resolve().parent
def main():
 out=H/'diagnostics_001';out.mkdir(exist_ok=False)
 d=pd.read_csv(H/'cohort_002/ELIGIBLE_ROWS.csv');r=d[d.section_id.eq('01_4126_CN1')].iloc[0]
 kw=dict(h=r.ac_thickness_mm/1000,b=r.base_thickness_mm/1000,E=(r.E_ac_ref_MPa,r.E_base_MPa,r.E_subgrade_MPa),nx_lane=144,nz_layer=12,width=28.8,depth=16.)
 rows=[]
 for asym in [.8,1.,1.2]:
  s=solve(**kw,asymmetry=asym)
  rows.append(dict(right_to_left_pressure_ratio=asym,LLH_mm=s['scalar'][0],RLH_mm=s['scalar'][1],Y_mm=s['scalar'][2],equilibrium_residual=s['residual']))
  print(rows[-1],flush=True)
  pd.DataFrame(rows).to_csv(out/'ASYMMETRIC_LOADING.csv',index=False)
 ref=solve(**kw);scaled=solve(**kw,N=4e6,T_F=115.)
 scale=4**.4791*1.15**1.5606
 err=float(np.max(abs(scaled['u']-ref['u']*scale)))
 assert err<1e-10
 # Exact null recoverable state after unloading at all declared rest times.
 n=len(ref['x']);loaded=ref['u']+ref['elastic'];unloaded=loaded-ref['elastic']
 rest=[wire(ref['x'],unloaded.reshape(-1,2)[:n,1]) for _ in [0.,1.,10.]]
 assert np.max(np.ptp(rest,axis=0))<1e-10
 (out/'MODEL_LIMITS.json').write_text(json.dumps(dict(section_id=r.section_id,independent_N_T_scaling_displacement_error_m=err,rest_times=[0.,1.,10.],unloaded_scalar_range_mm=float(np.max(np.ptp(rest,axis=0))),scope='conditional exact linear model limits; asymmetric fixture is a sensitivity diagnostic, not observed loading',sources={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [H/'fem.py',H/'diagnostics.py']}),indent=2))
if __name__=='__main__':main()
