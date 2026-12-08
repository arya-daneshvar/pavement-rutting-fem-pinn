"""Physical-strain-screened conditional forecast after diagnostic fit failure.

Uses no reserved depths. The 5% engineering screen and last-calibration
observation update are fixed before this variant is scored. This is still a
retrospective follow-up experiment, not a prospectively blind validation.
"""
from pathlib import Path
import json,hashlib,shutil
import numpy as np
import pandas as pd
import fem_contact_physical as fem
from forcing import weights
P=Path(__file__).resolve().parent;OLD=P/'model_001';OUT=P/'model_002'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
 OUT.mkdir(exist_ok=True);(OUT/'states').mkdir(exist_ok=True)
 (OUT/'PROTOCOL_BEFORE_SCORING.json').write_text(json.dumps(dict(strain_screen=.05,screen_status='declared engineering small-strain applicability screen, not measured yield/failure limit',reason='unconstrained calibration requires 24-44 percent internal permanent strain',coefficient='min(unconstrained early-data optimum, .05/max unit permanent strain through declared forcing horizon)',origin='last calibration survey for FEM and every comparison',coefficient_data='earlier surveys only',reserved_depths_read_by_this_runner=False,chronology='variant added after diagnostic-fit kinematic failure; original evaluation had been launched, so not blind validation',interpretation='conditional anchored progression only; internal initial state and residual-stress accuracy remain unresolved'),indent=2))
 previous=json.loads((OLD/'FREEZE.json').read_text())
 for name,digest in previous['files'].items():
  if sha(P/name)!=digest:raise ValueError('original freeze changed: '+name)
 cfgs=json.loads((P/'inputs/materials.json').read_text());params=pd.read_csv(OLD/'PARAMETERS.csv');cal=pd.read_csv(P/'inputs/calibration_surveys.csv',parse_dates=['date']);future=pd.read_csv(P/'inputs/evaluation_schedule.csv',parse_dates=['date']);surfaces=pd.read_csv(OLD/'SURFACES.csv');predictions=[];monthly=[];newparams=[];audits=[];selection=json.loads((P/'NUMERICAL_SELECTION.json').read_text())
 if not (OUT/'kernels').exists():(OUT/'kernels').symlink_to('../model_001/kernels',target_is_directory=True)
 for cfg in cfgs:
  s=cfg['section'];old=params[params.section==s].iloc[0];last=cal[cal.section==s].sort_values('date').iloc[-1]
  # Source is nonpositive in zz, and all exposure/thermal weights are
  # nonnegative. Its pointwise magnitude is monotone across this history;
  # the final planned-state maximum therefore screens the complete window.
  cap=float(old.primary_c*.05/old.primary_checkpoint_max_abs_ep_zz);c=min(float(old.primary_c),cap);ratio=c/old.primary_c
  row=old.to_dict();row.update(primary_c=c,unconstrained_c=float(old.primary_c),strain_cap_c=cap,cap_active=bool(c<old.primary_c),primary_checkpoint_max_abs_ep_zz=float(old.primary_checkpoint_max_abs_ep_zz*ratio),origin_date=str(last.date.date()),origin_y_mm=float(last.y_mm),origin_left_mm=float(last.left_mm),origin_right_mm=float(last.right_mm),origin_N=float(last.N));newparams.append(row)
  a=surfaces[surfaces.section==s];x=np.sort(a.x_m.unique());origin=a[a.date==str(last.date.date())].sort_values('x_m').permanent_down_mm.to_numpy()*ratio/1000
  r0=np.array([fem.straightedge(x,origin,-.9),fem.straightedge(x,origin,.9)])*1000
  f,W,audit=weights(cfg,10.,False);audits.append(dict(section=s,**audit));index={d:i for i,d in enumerate(f.date)}
  # Raw basis surfaces read from the frozen original surface states are
  # available at every survey. Monthly unit fields use frozen basis vectors.
  m=fem.Mesh(cfg,selection['level'],selection['extent']);base=[]
  for T in cfg['E_temperatures_c']:
   d=np.load(OLD/'kernels'/f'{s}_T{T:g}.npz');u=fem.State(d['permanent_hi'],d['permanent_lo']);base.append(m.query(u,np.c_[x,np.zeros(len(x))])[0][:,1])
  dates=pd.date_range(last.date,future[future.section==s].date.max(),freq='ME').union(pd.DatetimeIndex(future[future.section==s].date)).union(pd.DatetimeIndex([last.date]))
  for date in dates:
   w=(c*W[index[date]])@np.array(base);rut=np.array([fem.straightedge(x,w,-.9),fem.straightedge(x,w,.9)])*1000
   left=float(last.left_mm+rut[0]-r0[0]);right=float(last.right_mm+rut[1]-r0[1]);monthly.append(dict(section=s,date=str(date.date()),N=float(f.loc[index[date],'N']),left_mm=left,right_mm=right,y_mm=max(left,right)))
  fm=future[future.section==s]
  for r in fm.itertuples():
   b=next(v for v in monthly if v['section']==s and v['date']==str(r.date.date()));predictions.append(dict(section=s,date=b['date'],N=r.N,split='evaluation',model='FEM_bounded_last_anchor',y_pred_mm=b['y_mm'],left_pred_mm=b['left_mm'],right_pred_mm=b['right_mm']))
   for model,slope,delta in [('linear_ESAL_last_anchor',old.linear_ESAL_coefficient,(r.N-last.N)/1e6),('lab_power_ESAL_last_anchor',old.lab_power_ESAL_coefficient,(r.N/1e6)**cfg['b']-(last.N/1e6)**cfg['b'])]:predictions.append(dict(section=s,date=b['date'],N=r.N,split='evaluation',model=model,y_pred_mm=float(last.y_mm+slope*delta),left_pred_mm=np.nan,right_pred_mm=np.nan))
   predictions.append(dict(section=s,date=b['date'],N=r.N,split='evaluation',model='persistence',y_pred_mm=float(last.y_mm),left_pred_mm=float(last.left_mm),right_pred_mm=float(last.right_mm)))
  for label in ['last_calibration','last_evaluation']:
   d=np.load(OLD/'states'/f'{s}_{label}.npz');vals={key:d[key] for key in d.files}
   for key in ['u_hi','u_lo','ep_zz_gauss','temperature_basis_weights','eigen_force']:vals[key]=vals[key]*ratio
   np.savez_compressed(OUT/'states'/f'{s}_{label}.npz',**vals)
  print(s,'bounded coefficient',c,'strain',row['primary_checkpoint_max_abs_ep_zz'],flush=True);del m,base
 pd.DataFrame(predictions).to_csv(OUT/'PREDICTIONS_FROZEN.csv',index=False);pd.DataFrame(newparams).to_csv(OUT/'PARAMETERS.csv',index=False);pd.DataFrame(monthly).to_csv(OUT/'MONTHLY_PROGRESSION.csv',index=False);(OUT/'FORCING_AUDIT.json').write_text(json.dumps(audits,indent=2))
 files=[P/'run_bounded.py',P/'PROTOCOL.md',P/'NUMERICAL_SELECTION.json',P/'SCOPE_DECISION.json',P/'inputs/materials.json',P/'inputs/calibration_surveys.csv',P/'inputs/evaluation_schedule.csv',P/'inputs/forcing_daily.csv',OLD/'FREEZE.json',OUT/'PROTOCOL_BEFORE_SCORING.json',OUT/'PREDICTIONS_FROZEN.csv',OUT/'PARAMETERS.csv',OUT/'MONTHLY_PROGRESSION.csv']+list((OLD/'kernels').glob('*.npz'))+list((OUT/'states').glob('*.npz'))
 (OUT/'FREEZE.json').write_text(json.dumps(dict(reserved_depths_read=False,full_field_pass=False,numerical_scope='same progression-only scope as model_001; residual stress diagnostic',strain_screen=.05,files={str(f.relative_to(P)):sha(f) for f in files}),indent=2))

if __name__=='__main__':main()
