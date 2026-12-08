"""Independent artifact, split, scalar, inference and equation replay audit."""
from pathlib import Path
import json,hashlib,sys,time
import numpy as np
import pandas as pd
import torch
from scipy.sparse import load_npz
from fem import solve,wire
from pinn import Net,FEATURES,features,infer as displacement_infer
from infer import predict
from report import metrics,TARGETS,masks
H=Path(__file__).resolve().parent;R=H.parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 out=H/'verification_001';out.mkdir(exist_ok=False);start=time.time();checks={}
 seal=json.loads((H/'teachers_001/SOURCE_SEAL.json').read_text())
 for name,digest in seal.items():assert sha(H/name)==digest,name
 settings=json.loads((H/'pinn_001/SETTINGS_BEFORE_FIT.json').read_text())
 for name,digest in settings['sources'].items():assert sha(H/name)==digest,name
 checks['source_seals']=True
 d=pd.read_csv(H/'cohort_002/ELIGIBLE_ROWS.csv');split=pd.read_csv(R/'multisection_field_20261102/audit_001/SPLITS.csv')
 match=d.merge(split,on=['section_id','physical_id','SURVEY_DATE'],validate='one_to_one',suffixes=('_saved','_original'))
 for k in ['section_role','evaluation_role','later_date']:assert (match[k+'_saved']==match[k+'_original']).all()
 assert d.groupby('physical_id').section_role.nunique().max()==1
 fit=d[d.evaluation_role.eq('training')].drop_duplicates('section_id');fit=fit[fit.section_id.isin(settings['training_cycles'])]
 assert set(fit.section_id)==set(settings['training_cycles'])
 f=np.stack([features(r) for _,r in fit.iterrows()]);assert np.allclose(f.mean(0),settings['feature_mean']);assert np.allclose(np.maximum(f.std(0),.05),settings['feature_sd'])
 checks['physical_splits_and_train_only_scaling']=True
 status=pd.read_csv(H/'teachers_001/STATUS.csv');assert set(status.section_id)==set(d.section_id)
 qualified=status[status.teacher_qualified];teacher_errors=[];inputs=[];weak_records=[]
 for _,st in qualified.iterrows():
  sid=st.section_id;folder=H/'teachers_001'/sid;t=np.load(folder/'TEACHER.npz');n=len(t['x'])
  scalar=wire(t['x'],t['u_m'].reshape(-1,2)[:n,1]);err=float(np.max(abs(scalar-t['scalar_mm'])));assert err<1e-9
  numerical=pd.read_csv(folder/'NUMERICS.csv');meta=json.loads((folder/'STATUS.json').read_text());scale=meta['max_exposure_scale']
  domain=numerical[(numerical.nx==144)&(numerical.nz==12)].drop_duplicates(['width','depth'])
  a=domain.iloc[-2][['LLH_mm','RLH_mm','Y_mm']].to_numpy(float);b=domain.iloc[-1][['LLH_mm','RLH_mm','Y_mm']].to_numpy(float)
  assert np.all(abs(a-b)*scale<=np.maximum(.02,.02*abs(b)*scale))
  final=numerical[(numerical.width==meta['domain'][0])&(numerical.nx>=144)].sort_values('nx')
  a=final.iloc[-2][['LLH_mm','RLH_mm','Y_mm']].to_numpy(float);b=final.iloc[-1][['LLH_mm','RLH_mm','Y_mm']].to_numpy(float)
  assert np.all(abs(a-b)*scale<=np.maximum(.02,.02*abs(b)*scale));assert numerical.residual.max()<1e-8
  teacher_errors.append(dict(section_id=sid,wire_replay_error_mm=err))
  for _,r in d[d.section_id.eq(sid)].iterrows():inputs.append(dict(row_id=r.row_id,**{k:r[k] for k in FEATURES},assumed_N=r.assumed_N,assumed_T_F=r.assumed_T_F,domain_width_m=meta['domain'][0],domain_depth_m=meta['domain'][1]))
 pd.DataFrame(teacher_errors).to_csv(out/'TEACHER_REPLAY.csv',index=False)
 inputs=pd.DataFrame(inputs);inputs.to_csv(out/'INFERENCE_INPUTS.csv',index=False)
 checks['all_teacher_scalar_and_numerical_gate_replay']=True
 saved=pd.read_csv(H/'pinn_001/PREDICTIONS.csv');replay=[]
 # Block FEM solving during full independent-checkpoint inference replay.
 import fem
 original=fem.solve
 def forbidden(*args,**kwargs):raise AssertionError('FEM solve attempted during inference')
 fem.solve=forbidden
 try:
  for seed in settings['seeds']:
   p=predict(H/f'pinn_001/seed_{seed}.pt',inputs);q=saved[saved.seed.eq(seed)].merge(p,on='row_id',validate='one_to_one')
   assert len(q)==len(inputs)
   error=max(float(abs(q['PINN_'+k]-q[k]).max()) for k in TARGETS);assert error<1e-9
   replay.append(dict(seed=seed,rows=len(q),max_prediction_error_mm=error,FEM_calls=0))
 finally:fem.solve=original
 pd.DataFrame(replay).to_csv(out/'CHECKPOINT_REPLAY.csv',index=False);checks['all_checkpoint_inference_no_FEM_no_outcomes']=True
 # Full weak residual over every free DOF, independent of sampled training loss.
 for seed in settings['seeds']:
  bundle=torch.load(H/f'pinn_001/seed_{seed}.pt',map_location='cpu',weights_only=False)
  net=Net(settings['feature_mean'],settings['feature_sd'],seed);net.load_state_dict(bundle['state_dict']);net.eval()
  for _,st in qualified.iterrows():
   folder=H/'teachers_001'/st.section_id;w=np.load(folder/'WEAK.npz');K=load_npz(folder/'WEAK_K.npz');r=d[d.section_id.eq(st.section_id)].iloc[0];meta=json.loads((folder/'STATUS.json').read_text())
   with torch.no_grad():u=net(torch.tensor(w['nodes']),torch.tensor(features(r)),*meta['domain']).numpy().ravel()
   residual=(K@u-w['f'])[w['free']];den=max(float(np.linalg.norm(w['f'][w['free']])),1e-12)
   x1=np.linspace(-1.8,1.8,721);x2=np.linspace(-1.8,1.8,1441)
   a=wire(x1,displacement_infer(net,r,x1,*meta['domain'])[:,1]);b=wire(x2,displacement_infer(net,r,x2,*meta['domain'])[:,1])
   delta=abs(a-b)*meta['max_exposure_scale'];tol=np.maximum(.02,.02*abs(b)*meta['max_exposure_scale'])
   weak_records.append(dict(seed=seed,section_id=st.section_id,section_role=st.section_role,normalized_free_force_L2=float(np.linalg.norm(residual)/den),wire_grid_change_at_max_exposure_mm=float(max(delta)),wire_grid_pass=bool(np.all(delta<=tol))))
 pd.DataFrame(weak_records).to_csv(out/'FULL_WEAK_RESIDUALS.csv',index=False);checks['full_weak_residuals_reported']=True;checks['PINN_wire_grid_checks_reported']=True
 allp=pd.read_csv(H/'evaluation_001/PAIRED_PREDICTIONS.csv');score=pd.read_csv(H/'evaluation_001/METRICS.csv');maxerr=0.
 assert np.isfinite(allp[['pred_'+k for k in TARGETS]].to_numpy(float)).all()
 assert set(allp.row_id)==set(d.loc[d.section_id.isin(qualified.section_id),'row_id'])
 for rr in score.itertuples():
  g=allp[(allp.model==rr.model)&(allp.seed==rr.seed)];mask=masks(g)[rr.evaluation];m=metrics(g.loc[mask,TARGETS[rr.target]],g.loc[mask,'pred_'+rr.target])
  for k,v in m.items():maxerr=max(maxerr,abs(v-getattr(rr,k)))
 assert maxerr<1e-9;assert allp.groupby(['model','seed']).row_id.nunique().nunique()==1
 checks['all_paired_field_metrics_recomputed']=True
 # Independent full solve replay on one training and one held physical section.
 solves=[]
 for role in ['training','section_holdout']:
  st=qualified[qualified.section_role.eq(role)].iloc[0];sid=st.section_id;r=d[d.section_id.eq(sid)].iloc[0];folder=H/'teachers_001'/sid
  nr=pd.read_csv(folder/'NUMERICS.csv').sort_values('nx').iloc[-1];s=solve(h=r.ac_thickness_mm/1000,b=r.base_thickness_mm/1000,E=(r.E_ac_ref_MPa,r.E_base_MPa,r.E_subgrade_MPa),nx_lane=int(nr.nx),nz_layer=int(nr.nz),width=nr.width,depth=nr.depth)
  t=np.load(folder/'TEACHER.npz');err=float(np.max(abs(s['u']-t['u_m'])));assert err<1e-10
  solves.append(dict(section_id=sid,max_displacement_replay_error_m=err,residual=s['residual']))
 pd.DataFrame(solves).to_csv(out/'FEM_SOLVE_REPLAY.csv',index=False);checks['independent_training_and_holdout_FEM_replay']=True
 result=dict(all_computational_checks_pass=all(checks.values()),checks=checks,field_physics_validated=False,initial_conditions_recovered=False,max_metric_replay_error_mm=maxerr,seconds=time.time()-start)
 (out/'VERIFICATION.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
