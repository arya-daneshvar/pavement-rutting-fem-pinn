"""Build qualified FE bases, calibrate early progression, freeze predictions.

Does not read evaluation_depths_RESERVED.csv. Run evaluate.py separately.
"""
from pathlib import Path
import json,hashlib,time,resource,shutil
import numpy as np
import pandas as pd
import fem_contact_physical as fem
from forcing import weights

P=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def coefficient(x,y):return float(np.clip(np.dot(x,y)/max(np.dot(x,x),1e-30),0,1e5))

def main():
 selection=json.loads((P/'NUMERICAL_SELECTION.json').read_text())
 decision_path=P/selection.get('decision_file',selection['qualification']+'/DECISION.json')
 decision=json.loads(decision_path.read_text())
 if not decision.get('progression_pass',decision['numerical_pass']):raise RuntimeError('progression numerical gates have not passed')
 for name,digest in decision['sources'].items():
  path=P/'inputs'/name if name=='materials.json' else P/name
  if sha(path)!=digest:raise RuntimeError('qualified source changed: '+name)
 cfgs=json.loads((P/'inputs/materials.json').read_text());cal=pd.read_csv(P/'inputs/calibration_surveys.csv',parse_dates=['date']);schedule=pd.read_csv(P/'inputs/evaluation_schedule.csv',parse_dates=['date'])
 out=P/'model_001';out.mkdir(exist_ok=True);(out/'kernels').mkdir(exist_ok=True);(out/'states').mkdir(exist_ok=True)
 predictions=[];parameters=[];forcing_audit=[];surfaces=[];checks=[];monthly=[]
 for cfg in cfgs:
  t0=time.time();s=cfg['section'];m=fem.Mesh(cfg,selection['level'],selection['extent']);ref=m.operator(21.1)
  knots=cfg['E_temperatures_c'];x=np.linspace(-1.8288,1.8288,3659);surf=[];states=[];source_strain=[];eigenforces=[]
  for T in knots:
   path=out/'kernels'/f'{s}_T{T:g}.npz'
   qualified=P/selection.get('basis_qualification',selection['qualification'])/'basis'/path.name
   if not path.exists() and qualified.exists():
    if sha(qualified)!=decision['basis_hashes'][qualified.name]:raise RuntimeError('qualified basis changed')
    shutil.copyfile(qualified,path)
   if path.exists():
    data=np.load(path);loaded=fem.State(data['loaded_hi'],data['loaded_lo']);permanent=fem.State(data['permanent_hi'],data['permanent_lo']);force=data['eigen_force']
   else:
    k=fem.kernel(m,T,ref);loaded=k['loaded'];permanent=k['permanent'];force=k['eigen_force'];checks.append(dict(section=s,T=T,checks=k['checks']))
    np.savez_compressed(path,loaded_hi=loaded.high,loaded_lo=loaded.low,permanent_hi=permanent.high,permanent_lo=permanent.low,eigen_force=force)
   states.append(permanent);eigenforces.append(force)
   surf.append(m.query(permanent,np.c_[x,np.zeros(len(x))])[0][:,1])
   _,strain,_=ref.action(loaded);source_strain.append(-np.maximum(-strain[:,:,1],0)*m.hma[None,:])
   (out/'KERNEL_CHECKS.json').write_text(json.dumps(checks,indent=2));print(s,T,'kernel ready',round(time.time()-t0,1),'s',flush=True)
  surf=np.array(surf);source_strain=np.array(source_strain)
  train=cal[cal.section==s].sort_values('date');future=schedule[schedule.section==s];visits=pd.concat([train[['section','date','N','split']],future.assign(split='evaluation')[['section','date','N','split']]]).sort_values('date')
  origin=train.iloc[0];last=train.iloc[-1]
  params=dict(section=s,origin_date=str(origin.date.date()),origin_y_mm=float(origin.y_mm),origin_left_mm=float(origin.left_mm),origin_right_mm=float(origin.right_mm),last_calibration_date=str(last.date.date()),b=cfg['b'],gamma=cfg['gamma_per_c'],training_surveys=len(train))
  for scenario,offset,constant in [('primary',10.,False),('air_offset_0C',0.,False),('air_offset_20C',20.,False),('constant_reference',0.,True)]:
   forcing,W,audit=weights(cfg,offset,constant);forcing_audit.append(dict(section=s,scenario=scenario,**audit));date_index={d:i for i,d in enumerate(forcing.date)}
   obsidx=np.array([date_index[d] for d in visits.date]);wobs=W[obsidx];wsurf=wobs@surf
   unit=np.array([[fem.straightedge(x,w,-.9),fem.straightedge(x,w,.9)] for w in wsurf])*1000
   increments=unit-unit[0];ntrain=len(train);y=train.y_mm.to_numpy()-origin.y_mm
   c=coefficient(increments[:ntrain].max(axis=1),y);params[scenario+'_c']=c
   for j,r in enumerate(visits.itertuples()):
    left=float(origin.left_mm+c*increments[j,0]);right=float(origin.right_mm+c*increments[j,1])
    predictions.append(dict(section=s,date=str(r.date.date()),N=r.N,split=r.split,model='FEM_'+scenario,y_pred_mm=max(left,right),left_pred_mm=left,right_pred_mm=right,zero_state_conditional_mm=float(c*unit[j].max()),field_multiplier=c))
   if scenario=='primary':
    monthdates=pd.date_range(origin.date,visits.date.max(),freq='ME').union(pd.DatetimeIndex(visits.date))
    mids=[date_index[d] for d in monthdates];msurf=W[mids]@surf
    for d,w in zip(monthdates,msurf):
     lunit=fem.straightedge(x,w,-.9)*1000;runit=fem.straightedge(x,w,.9)*1000
     left=float(origin.left_mm+c*(lunit-unit[0,0]));right=float(origin.right_mm+c*(runit-unit[0,1]))
     monthly.append(dict(section=s,date=str(d.date()),N=float(forcing.loc[forcing.date==d,'N'].iloc[0]),left_mm=left,right_mm=right,y_mm=max(left,right),split='calibration' if d<=pd.Timestamp('1996-12-31') else 'evaluation'))
    for j,r in enumerate(visits.itertuples()):
     surfaces.append(pd.DataFrame(dict(section=s,date=str(r.date.date()),x_m=x,permanent_down_mm=c*wsurf[j]*1000,progression_from_first_mm=c*(wsurf[j]-wsurf[0])*1000)))
    for label,j in [('last_calibration',ntrain-1),('last_evaluation',len(visits)-1)]:
     coeffs=c*wobs[j];hi=sum(v*u.high for v,u in zip(coeffs,states));lo=sum(v*u.low for v,u in zip(coeffs,states));ep=np.einsum('t,tqe->qe',coeffs,source_strain);fstate=sum(v*f for v,f in zip(coeffs,eigenforces));u=fem.State(hi,lo)
     internal,es,energy=ref.action(u);superposition_residual=float(np.linalg.norm((internal-fstate)[m.free])/np.linalg.norm(fstate[m.free]))
     u,es,statecheck=ref.solve(fstate,external=False);hi=u.high;lo=u.low
     checks.append(dict(section=s,checkpoint=label,physical_equilibrium=statecheck['physical_equilibrium'],superposition_residual_diagnostic=superposition_residual,max_abs_ep_zz=float(abs(ep).max())))
     np.savez_compressed(out/'states'/f'{s}_{label}.npz',nodes=m.nodes,elements=m.elements,layer=m.layer,u_hi=hi,u_lo=lo,ep_zz_gauss=ep,temperature_basis_weights=coeffs,eigen_force=fstate,date=str(visits.iloc[j].date.date()),C_reference_pa=ref.C)
    params['primary_checkpoint_max_abs_ep_zz']=float(abs(ep).max())
  for model,exposure in [('linear_ESAL',(visits.N.to_numpy()-origin.N)/1e6),('lab_power_ESAL',(visits.N.to_numpy()/1e6)**cfg['b']-(origin.N/1e6)**cfg['b'])]:
   a=coefficient(exposure[:len(train)],train.y_mm.to_numpy()-origin.y_mm);params[model+'_coefficient']=a
   for j,r in enumerate(visits.itertuples()):
    predictions.append(dict(section=s,date=str(r.date.date()),N=r.N,split=r.split,model=model,y_pred_mm=float(origin.y_mm+a*exposure[j]),left_pred_mm=np.nan,right_pred_mm=np.nan,zero_state_conditional_mm=np.nan,field_multiplier=a))
  for r in visits.itertuples():predictions.append(dict(section=s,date=str(r.date.date()),N=r.N,split=r.split,model='persistence',y_pred_mm=float(last.y_mm),left_pred_mm=float(last.left_mm),right_pred_mm=float(last.right_mm),zero_state_conditional_mm=np.nan,field_multiplier=0.))
  parameters.append(params);print(s,'complete',round(time.time()-t0,1),'s',flush=True)
  del m,ref,states,source_strain,surf
 pd.DataFrame(predictions).to_csv(out/'PREDICTIONS_FROZEN.csv',index=False);pd.DataFrame(parameters).to_csv(out/'PARAMETERS.csv',index=False);pd.concat(surfaces).to_csv(out/'SURFACES.csv',index=False);pd.DataFrame(monthly).to_csv(out/'MONTHLY_PROGRESSION.csv',index=False)
 (out/'FORCING_AUDIT.json').write_text(json.dumps(forcing_audit,indent=2));(out/'STATE_CHECKS.json').write_text(json.dumps(checks,indent=2))
 files=[P/'PROTOCOL.md',P/'inputs/materials.json',P/'inputs/calibration_surveys.csv',P/'inputs/evaluation_schedule.csv',P/'inputs/forcing_daily.csv',P/'NUMERICAL_SELECTION.json',decision_path,P/selection['qualification']/'DECISION.json',P/'fem_contact.py',P/'fem_contact_physical.py',P/'forcing.py',P/'run_model.py',out/'PREDICTIONS_FROZEN.csv',out/'PARAMETERS.csv',out/'SURFACES.csv',out/'MONTHLY_PROGRESSION.csv',out/'FORCING_AUDIT.json',out/'STATE_CHECKS.json']+list((out/'kernels').glob('*.npz'))+list((out/'states').glob('*.npz'))
 (out/'FREEZE.json').write_text(json.dumps(dict(evaluation_depths_loaded=False,numerical_scope=decision['scope'],full_field_pass=decision.get('full_field_pass',decision['numerical_pass']),files={str(f.relative_to(P)):sha(f) for f in files},max_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),indent=2))

if __name__=='__main__':main()
