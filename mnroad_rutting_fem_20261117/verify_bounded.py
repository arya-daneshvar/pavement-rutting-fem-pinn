"""Fresh state equilibrium replay and independent bounded-forecast audit."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
import fem_contact_physical as f
from qualify import rel
P=Path(__file__).resolve().parent;M=P/'model_002';E=P/'evaluation_002'

def main():
 freeze=json.loads((M/'FREEZE.json').read_text());hashes={name:hashlib.sha256((P/name).read_bytes()).hexdigest()==value for name,value in freeze['files'].items()};selection=json.loads((P/'NUMERICAL_SELECTION.json').read_text());cfgs=json.loads((P/'inputs/materials.json').read_text());states=[]
 for cfg in cfgs:
  m=f.Mesh(cfg,selection['level'],selection['extent']);op=m.operator(21.1)
  for label in ['last_calibration','last_evaluation']:
   d=np.load(M/'states'/f"{cfg['section']}_{label}.npz");u=f.State(d['u_hi'],d['u_lo']);force=d['eigen_force'];internal,_,_=op.action(u);res=float(np.linalg.norm((internal-force)[m.free])/np.linalg.norm(force[m.free]));fresh,_,fc=op.solve(force,external=False);delta=rel(f.scalar(m,u),f.scalar(m,fresh));maxep=float(abs(d['ep_zz_gauss']).max());states.append(dict(section=cfg['section'],checkpoint=label,physical_equilibrium=res,independent_scalar_replay_relative=delta,max_integration_point_permanent_zz=maxep))
  del m,op
 paired=pd.read_csv(E/'PAIRED_PREDICTIONS.csv');met=pd.read_csv(E/'METRICS.csv');errors=[]
 for r in met.itertuples():
  b=paired[paired.model==r.model];err=b.y_pred_mm-b.y_mm;errors.append(float(abs(np.sqrt((err**2).mean())-r.RMSE_mm)))
 monthly=pd.read_csv(M/'MONTHLY_PROGRESSION.csv');pred=pd.read_csv(M/'PREDICTIONS_FROZEN.csv');same=pred[pred.model=='FEM_bounded_last_anchor'].merge(monthly[['section','date','y_mm']],on=['section','date']);curve_error=float(abs(same.y_pred_mm-same.y_mm).max())
 scope=json.loads((P/'SCOPE_DECISION.json').read_text());passed=bool(all(hashes.values()) and scope['progression_pass'] and max(s['physical_equilibrium'] for s in states)<1e-8 and max(s['independent_scalar_replay_relative'] for s in states)<1e-8 and max(s['max_integration_point_permanent_zz'] for s in states)<=.05+1e-12 and max(errors)<1e-10 and curve_error<1e-10)
 result=dict(artifact_verification_pass=passed,full_mechanical_field_qualification_pass=scope['full_field_pass'],freeze_hashes_match=all(hashes.values()),states=states,metric_replay_max_error_mm=max(errors),curve_replay_max_error_mm=curve_error,scope='conditional anchored rutting/deformation; residual stresses diagnostic; 5% integration-point screen is not material-law validation')
 (E/'VERIFICATION.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

if __name__=='__main__':main()
