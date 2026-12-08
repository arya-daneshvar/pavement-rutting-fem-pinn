"""Replay the saved split displacement state without factoring a stiffness matrix."""
from pathlib import Path
import json,hashlib
import numpy as np
from transverse_fourier_nocycle import Model,constitutive
P=Path(__file__).resolve().parent;O=P/'split_precision_probe_001'
protocol=json.loads((O/'PROTOCOL_BEFORE_RUN.json').read_text());record=json.loads((O/'VERIFICATION.json').read_text())
seals=all(hashlib.sha256((P/f).read_bytes()).hexdigest()==v for f,v in protocol['source_sha256'].items())
s=np.load(O/'SPLIT_STATE.npz');m=Model(2,384,256,k=0)
materials=json.loads((P/'fwd_inputs_001/MATERIALS.json').read_text());C=constitutive(np.asarray(materials['2018-04-24'])*1e6)
e1,_,w=m.gp_fields(s['u_high']);e2,_,_=m.gp_fields(s['u_low']);eps=e1+e2
sigma=np.einsum('eij,eqj->eqi',C[m.layer],eps,optimize=True);force=m.load()
residual=m.rhs(C,eps)-force;eq=float(np.linalg.norm(residual[m.free])/max(np.linalg.norm(force[m.free]),1.))
energy=.5*float(np.real(np.einsum('eqi,eqi,eq->',eps.conj(),sigma,w,optimize=True)));work=.5*float(np.real(np.vdot(force,s['u_high'])+np.vdot(force,s['u_low'])))
es=float(np.linalg.norm(eps-s['strain'])/max(np.linalg.norm(s['strain']),1e-20));ss=float(np.linalg.norm(sigma-s['stress'])/max(np.linalg.norm(s['stress']),1e-20))
passed=bool(seals and es<1e-12 and ss<1e-12 and eq<1e-8 and np.isclose(eq,record['iterations'][-1]['physical_free_equilibrium'],rtol=1e-10,atol=1e-14) and abs(energy-work)/max(abs(energy),1e-20)<1e-8)
result=dict(passed=passed,source_seals_passed=seals,saved_strain_replay_relative=es,saved_stress_replay_relative=ss,replayed_equilibrium_relative=eq,replayed_energy_relative=abs(energy-work)/max(abs(energy),1e-20),material_input_sha256=hashlib.sha256((P/'fwd_inputs_001/MATERIALS.json').read_bytes()).hexdigest(),split_state_sha256=hashlib.sha256((O/'SPLIT_STATE.npz').read_bytes()).hexdigest(),scope='One loaded state, no full-history qualification or profile fit')
(O/'INDEPENDENT_REPLAY.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2));assert passed
