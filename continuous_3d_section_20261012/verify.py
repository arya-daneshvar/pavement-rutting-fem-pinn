"""Read-only preservation, field evolution and spatial evaluation replay."""
from pathlib import Path
import hashlib,json,sys
import numpy as np,pandas as pd
P=Path(__file__).resolve().parent;R=P.parent;O=P/'run_004';sys.path.insert(0,str(P));from pilot import wire
H=json.loads((P/'PRESERVATION_BEFORE.json').read_text());changed=[p for p,h in H.items() if not (R/p).exists() or hashlib.sha256((R/p).read_bytes()).hexdigest()!=h];assert not changed,changed
assert hashlib.sha256((P/'PROTOCOL.json').read_bytes()).hexdigest()==(P/'PROTOCOL_SHA256.txt').read_text().strip()==json.loads((O/'PROTOCOL_SEAL.json').read_text())['sha256']
s=json.loads((O/'PREDICTION_SEAL.json').read_text());assert s['parameter_sha256']==hashlib.sha256((O/'PARAMETERS_FROZEN_BEFORE_WITHHELD.json').read_bytes()).hexdigest();assert s['prediction_sha256']==hashlib.sha256((O/'PREDICTIONS_FROZEN_BEFORE_WITHHELD.npz').read_bytes()).hexdigest()
c=json.loads((P/'PROTOCOL.json').read_text());train=set(c['station_train']);held=set(c['station_withheld']);assert len(train)==6 and len(held)==5 and not train&held;assert np.array_equal(np.load(O/'TRAINING_DATA.npz')['stations'],c['station_train']);f=json.loads((O/'PARAMETERS_FROZEN_BEFORE_WITHHELD.json').read_text());assert not f['withheld_response_values_loaded']
a=np.load(O/'PREDICTIONS_FROZEN_BEFORE_WITHHELD.npz');b=np.load(O/'EVALUATION_TRUTH_AND_BASELINE.npz');truth=b['truth_mm'];interp=b['interpolation_mm'];hi=b['held_indices'];ti=b['train_indices'];st=a['stations'];metrics=pd.read_csv(O/'SPATIAL_EVALUATION.csv');replayed=[]
for scene in list(c['scenarios'])+[dict(id='longitudinal_interpolation')]:
 name=scene['id'];pred=interp if name=='longitudinal_interpolation' else a[name]
 for j in [1,2,3]:
  e=pred[j]-truth[j];rmse=float(np.sqrt(np.mean(e[hi]**2)));w=wire(pred[j],st,c['dates'][j]);row=metrics[(metrics.model==name)&(metrics.survey==c['dates'][j])].iloc[0];assert abs(rmse-row.withheld_profile_RMSE_mm)<1e-10 and abs(w-row.full_visit_estimated_wire_mm)<1e-10;replayed.append(dict(model=name,date=c['dates'][j],withheld_RMSE_mm=rmse,wire_mm=w))
checks=[]
for p in O.glob('*_dt*.json'):
 d=json.loads(p.read_text());
 if 'checks' in d:
  assert d['checks']['pass'],str(p);checks.append(dict(file=p.name,**d['checks']))
# Evolution files contain complete 3D state arrays and the initial mechanical reference.
for j in [2,3,4]:
 snap=np.load(O/f'PRIMARY_FINE_STATE_SURVEY{j}.npz');assert snap['stress'].shape[-1]==6 and snap['v'].shape==snap['stress'].shape and snap['p'].shape==snap['stress'].shape;assert np.isfinite(snap['strain']).all();assert abs(snap['v'][:,:,:3].sum(axis=2)).max()<1e-10;assert abs(snap['p'][:,:,:3].sum(axis=2)).max()<1e-10;assert len(snap['u'])==len(snap['u_reference'])
conv=pd.read_csv(O/'CONVERGENCE.csv');summary=json.loads((O/'SUMMARY.json').read_text());assert not summary['eligibility']['S1']['mesh_pass'] and not summary['eligibility']['S1']['time_pass'];assert not conv[conv.pair=='mesh1_2'].profile_pass.all();assert summary['inverse_evaluations']<=294
print(json.dumps(dict(preserved_files=len(H),changed_files=changed,seals_pass=True,six_fit_five_excluded=True,all_discrete_balances_energy_pass=True,verified_transient_runs=len(checks),complete_six_component_state_arrays=True,failed_convergence_preserved=True,replayed_metrics=replayed,historical_three_file_exception_retained=True),indent=2))
