"""Independent saved-artifact audits and fresh equilibrium state replay."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
import fem_contact_physical as fem
from qualify import rel
from forcing import weights
P=Path(__file__).resolve().parent

def main():
 sel=json.loads((P/'NUMERICAL_SELECTION.json').read_text());Q=P/sel['qualification'];M=P/'model_001';E=P/'evaluation_001';freeze=json.loads((M/'FREEZE.json').read_text())
 hashes={name:hashlib.sha256((P/name).read_bytes()).hexdigest()==digest for name,digest in freeze['files'].items()}
 cfgs=json.loads((P/'inputs/materials.json').read_text());rows=[]
 # Recompute every required convergence norm directly from saved raw fields.
 convergence=pd.read_csv(Q/'CONVERGENCE.csv')
 for r in convergence.itertuples():
  pair=[(2,1536),(3,1536)] if r.comparison=='mesh_required' else [(3,3072),(3,6144)]
  data=[]
  for j,(level,extent) in enumerate(pair):
   name=f'{r.section}_L{level}_D{extent}_T{r.T:g}.npz';path=P/([r.case_a,r.case_b][j]) if hasattr(r,'case_a') else Q/name
   if not path.exists():path=P/'qualification_004'/name
   a=np.load(path);key='rut_m' if r.quantity=='straightedge' else r.phase+'_'+r.quantity
   value=a[key]
   if r.region.startswith('layer_'):value=value[a['group']==int(r.region.split('_')[-1])]
   data.append(value)
  rows.append(dict(phase=r.phase,quantity=r.quantity,recorded=r.relative,replayed=rel(*data),passed=rel(*data)<=.02))
 conv=pd.DataFrame(rows);conv.to_csv(E/'INDEPENDENT_CONVERGENCE.csv',index=False)
 # Fresh factorization and physical solve for each final retained state.
 states=[]
 for cfg in cfgs:
  s=cfg['section'];m=fem.Mesh(cfg,sel['level'],sel['extent']);op=m.operator(21.1)
  sources=[]
  for T in cfg['E_temperatures_c']:
   data=np.load(M/'kernels'/f'{s}_T{T:g}.npz');u=fem.State(data['loaded_hi'],data['loaded_lo']);_,strain,_=op.action(u);sources.append(-np.maximum(-strain[:,:,1],0)*m.hma[None,:])
  forcing,W,_=weights(cfg,10.,False);parameter=pd.read_csv(M/'PARAMETERS.csv').set_index('section').loc[s,'primary_c']
  for label in ['last_calibration','last_evaluation']:
   a=np.load(M/'states'/f'{s}_{label}.npz');saved=fem.State(a['u_hi'],a['u_lo']);force=a['eigen_force'];replayed,es,check=op.solve(force,external=False)
   datum1=fem.scalar(m,saved);datum2=fem.scalar(m,replayed)
   internal,_,_=op.action(saved);res=float(np.linalg.norm((internal-force)[m.free])/np.linalg.norm(force[m.free]))
   eps_replay=np.einsum('t,tqe->qe',a['temperature_basis_weights'],np.array(sources));ep_error=rel(eps_replay,a['ep_zz_gauss'])
   ix=forcing.index[forcing.date==pd.Timestamp(str(a['date']))][0];weight_error=float(np.max(abs(parameter*W[ix]-a['temperature_basis_weights'])))
   states.append(dict(section=s,checkpoint=label,saved_physical_equilibrium=res,fresh_solve_physical_equilibrium=check['physical_equilibrium'],scalar_replay_relative=rel(datum1,datum2),permanent_state_replay_relative=ep_error,forcing_weight_replay_abs=weight_error,permanent_state_max_abs=float(abs(a['ep_zz_gauss']).max())))
  del m,op
 # Reconstruct station-first target directly from the raw immutable extraction.
 raw=pd.read_csv(P/'raw/FIELD_RUTTING_MV.csv');raw['date']=pd.to_datetime(raw.DATE_OF_TEST,format='%m/%d/%y %H:%M:%S').dt.strftime('%Y-%m-%d')
 observed=pd.concat([pd.read_csv(P/'inputs/calibration_surveys.csv'),pd.read_csv(P/'inputs/evaluation_depths_RESERVED.csv')]);target_errors=[]
 for r in observed.itertuples():
  cfg=next(c for c in cfgs if c['section']==r.section);a=raw[(raw.SECTION_ID==r.section)&(raw.date==r.date)&raw.STATION.isin(cfg['panel'])].dropna(subset=['STRAIGHT_EDGE_LWP_DEPTH_IN','STRAIGHT_EDGE_RWP_DEPTH_IN']).drop_duplicates(['date','STATION'])
  y=25.4*max(a.STRAIGHT_EDGE_LWP_DEPTH_IN.mean(),a.STRAIGHT_EDGE_RWP_DEPTH_IN.mean());target_errors.append(abs(y-r.y_mm))
 paired=pd.read_csv(E/'PAIRED_PREDICTIONS.csv');met=pd.read_csv(E/'METRICS.csv');metric_errors=[]
 for r in met.itertuples():
  a=paired[(paired.split==r.split)&(paired.model==r.model)];err=a.y_pred_mm-a.y_mm;metric_errors.append(abs(np.sqrt((err**2).mean())-r.RMSE_mm))
 audit=json.loads((M/'FORCING_AUDIT.json').read_text())
 check=dict(all_freeze_hashes_match=all(hashes.values()),required_convergence_count=len(conv),all_required_convergence_pass=bool(conv.passed.all()),convergence_max_replay_difference=float(max(abs(conv.recorded-conv.replayed))),source_target_max_replay_error_mm=float(max(target_errors)),metric_max_replay_error_mm=float(max(metric_errors)),zero_exposure_state_increment_max=float(max(r['zero_recorded_exposure_increments_max'] for r in audit)),power_block_max_error=float(max(r['power_telescope_error'] for r in audit)),state_replays=states)
 primary=conv[(conv.phase=='load')|(conv.quantity!='stress')];check['all_progression_convergence_pass']=bool(primary.passed.all())
 passed=bool(all(hashes.values()) and primary.passed.all() and check['convergence_max_replay_difference']<1e-12 and max(target_errors)<1e-10 and max(metric_errors)<1e-10 and max(r['saved_physical_equilibrium'] for r in states)<1e-8 and max(r['scalar_replay_relative'] for r in states)<1e-8 and max(r['permanent_state_replay_relative'] for r in states)<1e-12 and max(r['forcing_weight_replay_abs'] for r in states)<1e-10)
 (E/'VERIFICATION.json').write_text(json.dumps(dict(pass_gate=passed,checks=check),indent=2));print(json.dumps(dict(pass_gate=passed,checks=check),indent=2))

if __name__=='__main__':main()
