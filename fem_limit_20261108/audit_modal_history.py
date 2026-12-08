"""Audit saved histories and same-grid time convergence without rerunning solves."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
from transverse_fourier_condensed_blockcg import Model,constitutive
P=Path(__file__).resolve().parent;O=P/'modal_history_smoke_002'
assert json.loads((O/'SMOKE_COMPLETED.json').read_text())['completed_cases']==6
protocol=json.loads((O/'PROTOCOL_BEFORE_RUN.json').read_text());ledger=json.loads((O/'PROCESS_LEDGER.json').read_text())
E=np.asarray(json.loads((P/'fwd_inputs_001/MATERIALS.json').read_text())['2018-04-24'])*1e6;C=constitutive(E)
rows=[];constitutive=[];records=[];checkpoint=[];rest=[]
for mode in [0,1]:
 m=Model(0,12,8,k=2*np.pi*mode/152.4);_,_,weights=m.gp_fields(np.zeros(m.nd,complex))
 for n in [4,8,16]:
  A=np.load(O/f'M{mode}_N{n}.npz');r=json.loads((O/f'M{mode}_N{n}.json').read_text());assert len(r['history_records'])==4*n+4
  expected=np.einsum('eij,eqj->eqi',C[m.layer],A['strain']-A['p'],optimize=True)
  constitutive.append(float(np.linalg.norm(expected-A['stress'])/max(np.linalg.norm(expected),1e-20)))
  records.extend(r['history_records']);checkpoint.append(r['checkpoint_relative_error']);rest.append(r['rest_state_change_relative'])
 for a,b in [(4,8),(8,16)]:
  A=np.load(O/f'M{mode}_N{a}.npz');B=np.load(O/f'M{mode}_N{b}.npz')
  for region,mask in [('all',np.ones(len(m.e),bool))]+[(f'layer_{7-l}',m.layer==l) for l in range(7)]:
   for quantity in ['p','strain','stress']:
    aa=A[quantity][mask];bb=B[quantity][mask];w=weights[mask]
    numerator=float(np.sum(abs(aa-bb)**2*w[:,:,None]));denominator=float(np.sum(abs(bb)**2*w[:,:,None]))
    value=float(np.sqrt(numerator/max(denominator,1e-40)))
    rows.append(dict(mode=mode,coarse_n=a,fine_n=b,region=region,quantity=quantity,relative_L2=value,required=a==8,passed=value<=.02))
  value=float(np.linalg.norm(A['surface_up_mm']-B['surface_up_mm'])/max(np.linalg.norm(B['surface_up_mm']),1e-20));absolute=float(max(abs(A['surface_up_mm']-B['surface_up_mm'])))
  rows.append(dict(mode=mode,coarse_n=a,fine_n=b,region='surface',quantity='surface',relative_L2=value,max_absolute_mm=absolute,required=a==8,passed=value<=.02 and absolute<=.05))
seals=all(hashlib.sha256((P/f).read_bytes()).hexdigest()==v for f,v in protocol['source_sha256'].items())
maxchecks=max(max(r['energy_relative'],r['global_energy_relative'],r['constitutive_relative'],max(r['checks'].values())) for r in records)
resources=len(ledger)==6 and all(r['exit_code']==0 and r['stop_reason'] is None for r in ledger)
passed=seals and resources and maxchecks<=1e-8 and max(constitutive)<1e-10 and max(checkpoint)<1e-10 and all(r['passed'] for r in rows if r['required']) and min(r['dissipation'] for r in records)>=-1e-12
pd.DataFrame(rows).to_csv(O/'TIME_CONVERGENCE.csv',index=False)
result=dict(passed=bool(passed),scope='coarse-grid synthetic load-rest-reload integration and same-grid time convergence only',cases=len(ledger),complete_record_count=len(records),source_seals_passed=seals,max_force_constitutive_energy_error=maxchecks,saved_state_constitutive_error=max(constitutive),independent_checkpoint_relative_error=max(checkpoint),max_required_time_relative_difference=max(r['relative_L2'] for r in rows if r['required']),rest_permanent_state_changes_relative=rest,peak_RSS_GiB=max(r['peak_RSS_bytes'] for r in ledger)/1024**3,spatial_dynamic_qualification=False,physical_rest_history_identified=False,permanent_parameters_identified=False,field_profile_fit_allowed=False,measured_profiles_used=False)
(O/'VERIFICATION.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2));assert passed
