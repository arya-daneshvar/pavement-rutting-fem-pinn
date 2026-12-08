"""Bounded continuous 3D inverse reconstruction with station-wise spatial exclusion."""
from pathlib import Path
import os,sys,json,hashlib,time,gc,argparse
os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('MPLCONFIGDIR','/private/tmp/section-3d-mpl')
P=Path(__file__).resolve().parent;R=P.parent;sys.path[:0]=[str(R),str(P)]
import numpy as np,pandas as pd
from scipy.optimize import minimize
from solver import Mesh,Transient
from ablation_study.wire_rut import visit_wire_depths,wire_reference_depths
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
C=json.loads((P/'PROTOCOL.json').read_text());START=time.monotonic();BOUNDS=np.array(C['bounds']);SX=np.linspace(-1.828995,1.828995,121)
def save(p,x):p.write_text(json.dumps(x,indent=2,default=lambda q:q.item() if isinstance(q,np.generic) else q.tolist())+'\n')
def guard():
 if time.monotonic()-START>C['budget']['wall_seconds']:raise TimeoutError('frozen3D budget exhausted')
def load(date,stations):return pd.read_parquet(R/C['source'],filters=[('section_id','==',C['section']),('SURVEY_DATE','==',pd.Timestamp(date)),('STATION','in',list(stations))])
def depth(d):
 d=d.sort_values('x_m');x=d.x_m.to_numpy();e=d.elevation_mm.to_numpy().copy();e-=np.interp(x,[x[0],x[-1]],[e[0],e[-1]]);return np.interp(SX,x,-e)
def physical(v):return BOUNDS[:,0]+v*(BOUNDS[:,1]-BOUNDS[:,0])
def normalized(v):return (np.array(v)-BOUNDS[:,0])/(BOUNDS[:,1]-BOUNDS[:,0])
def wire(arr,stations,date):
 df=pd.concat([pd.DataFrame(dict(profile_id=str(s),section_id=C['section'],target_date=date,x_m=SX,target_surface_depth_mm=arr[i],prediction_mm=arr[i])) for i,s in enumerate(stations)]);return float(visit_wire_depths(df).predicted_max_mean_wire_mm.iloc[0])

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--resume-from');a=ap.parse_args();O=Path(a.out);O.mkdir(exist_ok=False);seal=hashlib.sha256((P/'PROTOCOL.json').read_bytes()).hexdigest();assert seal==(P/'PROTOCOL_SHA256.txt').read_text().strip();assert json.loads((P/'MATERIAL_AND_PATCH_CHECKS.json').read_text())['pass_gate'];save(O/'PROTOCOL_SEAL.json',dict(sha256=seal))
 dates=C['dates'];train=np.array(C['station_train']);held=np.array(C['station_withheld']);allst=np.sort(np.r_[train,held]);ti=np.array([np.flatnonzero(allst==s)[0] for s in train]);hi=np.array([np.flatnonzero(allst==s)[0] for s in held]);D=[load(d,train) for d in dates];Y=np.array([[depth(d[np.isclose(d.STATION,s)]) for s in train] for d in D]);times=np.array([(pd.Timestamp(d)-pd.Timestamp(dates[0])).days/365.25 for d in dates]);native=np.sort(D[0][np.isclose(D[0].STATION,train[0])].x_m.unique());evaluations=[];fits=[];coarse=Mesh(*C['geometry']['mesh_levels'][0],SX,train,Y[0],native);meshinfo=[];call_count=0
 def fit_one(mesh,scene,start,maxfev,label):
  nonlocal call_count
  ctx=Transient(mesh,scene);best=None;stage_count=0
  class StageCap(Exception):pass
  def obj(v):
   nonlocal call_count,best,stage_count
   guard()
   if stage_count>=maxfev:raise StageCap()
   stage_count+=1;theta=physical(v);result=ctx.simulate(theta,times,.25,SX,train);call_count+=1
   if not result['checks']['pass']:raise RuntimeError('3D mechanics/energy check failed during fit '+str(result['checks']))
   mse=float(np.mean((result['profiles_mm'][1:]-Y[1:])**2));entry=dict(label=label,scene=scene['id'],call=call_count,mse_mm2=mse,theta=theta.tolist(),checks=result['checks']);evaluations.append(entry)
   if best is None or mse<best['mse']:best=dict(mse=mse,theta=theta.tolist(),normalized=np.array(v).copy())
   if call_count%8==0:print('FIT',label,'call',call_count,'RMSE',round(np.sqrt(mse),3),flush=True)
   return mse
  try:
   res=minimize(obj,normalized(start),method='L-BFGS-B',bounds=[(0,1)]*6,options=dict(maxfun=maxfev,maxiter=20,eps=.002,gtol=1e-4,ftol=1e-6));success=bool(res.success);message=str(res.message)
  except StageCap:success=False;message='frozen evaluation cap reached; best stable parameters retained'
  record=dict(scene=scene['id'],stage=label,theta=best['theta'],training_RMSE_mm=float(np.sqrt(best['mse'])),optimizer_success=success,optimizer_message=message,evaluations=stage_count);save(O/f'FIT_{label}.json',record);del ctx;gc.collect();return record
 if a.resume_from:
  source=Path(a.resume_from);frozen=json.loads((source/'PARAMETERS_FROZEN_BEFORE_WITHHELD.json').read_text());assert not frozen['withheld_response_values_loaded'];primary=frozen['primary'];fits=frozen['fits'];refit=frozen['medium_refit'];call_count=frozen['inverse_evaluations'];medium=Mesh(*C['geometry']['mesh_levels'][1],SX,train,Y[0],native);scene=next(s for s in C['scenarios'] if s['id']==primary);old=next(f for f in fits if f['scene']==primary);sv=np.array(json.loads((source/'LOCAL_IDENTIFIABILITY.json').read_text())['normalized_parameter_singular_values']);(O/'PARAMETERS_FROZEN_BEFORE_WITHHELD.json').write_bytes((source/'PARAMETERS_FROZEN_BEFORE_WITHHELD.json').read_bytes());(O/'LOCAL_IDENTIFIABILITY.json').write_bytes((source/'LOCAL_IDENTIFIABILITY.json').read_bytes());save(O/'RESUME_PROVENANCE.json',dict(source=str(source),parameter_sha256=hashlib.sha256((source/'PARAMETERS_FROZEN_BEFORE_WITHHELD.json').read_bytes()).hexdigest(),no_optimizer_invoked=True))
 else:
  for scene in C['scenarios']:
   print('BEGIN',scene['id'],'coarse inverse',flush=True);start=next(f for f in json.loads((P/'run_003/PARAMETERS_FROZEN_BEFORE_WITHHELD.json').read_text())['fits'] if f['scene']==scene['id'])['theta'];fits.append(fit_one(coarse,scene,start,84,scene['id']+'_coarse'))
  primary=min(fits,key=lambda v:v['training_RMSE_mm'])['scene'];medium=Mesh(*C['geometry']['mesh_levels'][1],SX,train,Y[0],native);scene=next(s for s in C['scenarios'] if s['id']==primary);old=next(f for f in fits if f['scene']==primary);refit=fit_one(medium,scene,old['theta'],42,primary+'_medium');old['theta']=refit['theta'];old['training_RMSE_mm_medium_refit']=refit['training_RMSE_mm']
  # Local sensitivity diagnostic only, on coarse mesh. No fit or selection from it.
  ctx=Transient(coarse,scene);base=normalized(old['theta']);center=ctx.simulate(physical(base),times,.25,SX,train)['profiles_mm'][1:].ravel();J=[]
  for j in range(6):
   v=base.copy();h=.01 if v[j]+.01<=1 else -.01;v[j]+=h;r=ctx.simulate(physical(v),times,.25,SX,train);J.append((r['profiles_mm'][1:].ravel()-center)/h)
  sv=np.linalg.svd(np.array(J).T,compute_uv=False);save(O/'LOCAL_IDENTIFIABILITY.json',dict(primary=primary,normalized_parameter_singular_values=sv.tolist(),condition_number=float(sv[0]/max(sv[-1],1e-30)),interpretation='local finite-difference sensitivity, not confidence bounds; seven extra diagnostic simulations'))
  del ctx;gc.collect();save(O/'PARAMETERS_FROZEN_BEFORE_WITHHELD.json',dict(primary=primary,fits=fits,medium_refit=refit,station_train=train.tolist(),station_withheld=held.tolist(),withheld_response_values_loaded=False,inverse_evaluations=call_count))
 np.savez_compressed(O/'TRAINING_DATA.npz',x_m=SX,stations=train,profiles_mm=Y,times_year=times)
 final=[];fine=None
 for level,mesh in [(0,coarse),(1,medium),(2,None)]:
  if level==2:mesh=Mesh(*C['geometry']['mesh_levels'][2],SX,train,Y[0],native);fine=mesh
  meshinfo.append(dict(level=level,nx=mesh.nx,ny=mesh.ny,nz=mesh.nz,elements=len(mesh.e),dof=mesh.nd,min_jacobian=float(mesh.w.min()),length_m=152.4))
  for scene in C['scenarios']:
   guard();f=next(f for f in fits if f['scene']==scene['id']);print('FINAL',scene['id'],'mesh',level,'DOF',mesh.nd,flush=True);ctx=Transient(mesh,scene);r=ctx.simulate(f['theta'],times,.125,SX,allst,retain=level==2 and scene['id']==primary);name=scene['id']+f'_mesh{level}_dt125';np.savez_compressed(O/(name+'.npz'),profiles_mm=r['profiles_mm'],history=r['history']);save(O/(name+'.json'),dict(checks=r['checks'],norms=r['norms'],theta=f['theta'],scenario=scene['id'],meshlevel=level,dt_year=.125));final.append(dict(name=name,scene=scene['id'],level=level,dt=.125,result=r))
   if r['snapshots']:
    for j,snap in enumerate(r['snapshots']):np.savez_compressed(O/f'PRIMARY_FINE_STATE_SURVEY{j+2}.npz',**snap)
   r['snapshots']=[];del ctx;gc.collect()
 save(O/'MESH_INFO.json',meshinfo);time_runs=[];scene=next(s for s in C['scenarios'] if s['id']==primary);f=next(f for f in fits if f['scene']==primary)
 for dt in [.25,.0625]:
  guard();print('TIME',primary,dt,flush=True);ctx=Transient(fine,scene);r=ctx.simulate(f['theta'],times,dt,SX,allst);name=primary+f'_fine_dt{dt:g}';np.savez_compressed(O/(name+'.npz'),profiles_mm=r['profiles_mm'],history=r['history']);save(O/(name+'.json'),dict(checks=r['checks'],norms=r['norms'],dt_year=dt));time_runs.append(dict(name=name,dt=dt,result=r));del ctx;gc.collect()
 checks=[]
 def compare(a,b,scene,pair):
  for j in range(1,4):
   A=a['profiles_mm'][j]-a['profiles_mm'][0];B=b['profiles_mm'][j]-b['profiles_mm'][0];err=float(abs(A-B).max());scale=float(abs(B).max());row=dict(scene=scene,pair=pair,survey=j+1,profile_difference_mm=err,profile_scale_mm=scale,profile_pass=err<=max(.00001,.02*scale));passnorm=True
   for k in ['stress_rms_Pa','v_rms','p_rms']:
    error=abs(a['norms'][j][k]-b['norms'][j][k]);reference=abs(b['norms'][j][k]);absolute=1 if k=='stress_rms_Pa' else 1e-9;row[k+'_fraction']=float(error/max(reference,absolute));passnorm &=error<=max(absolute,.02*reference)
   row['internal_norms_pass']=bool(passnorm);checks.append(row)
 for scene in C['scenarios']:
  rr=[r for r in final if r['scene']==scene['id']];compare(rr[0]['result'],rr[1]['result'],scene['id'],'mesh0_1');compare(rr[1]['result'],rr[2]['result'],scene['id'],'mesh1_2')
 primaryfine=next(r['result'] for r in final if r['scene']==primary and r['level']==2);compare(time_runs[0]['result'],primaryfine,primary,'dt250_125');compare(primaryfine,time_runs[1]['result'],primary,'dt125_0625');pd.DataFrame(checks).to_csv(O/'CONVERGENCE.csv',index=False)
 # All withheld predictions and fit parameters are frozen before loading withheld profiles.
 pred={r['scene']:r['result']['profiles_mm'] for r in final if r['level']==2};np.savez_compressed(O/'PREDICTIONS_FROZEN_BEFORE_WITHHELD.npz',**pred,stations=allst,x_m=SX);save(O/'PREDICTION_SEAL.json',dict(parameter_sha256=hashlib.sha256((O/'PARAMETERS_FROZEN_BEFORE_WITHHELD.json').read_bytes()).hexdigest(),prediction_sha256=hashlib.sha256((O/'PREDICTIONS_FROZEN_BEFORE_WITHHELD.npz').read_bytes()).hexdigest()))
 # Spatial gap evaluation. Held stations never supplied initial mesh or inverse target values.
 held_frames=[load(date,held) for date in dates];Yheld=np.array([[depth(d[np.isclose(d.STATION,s)]) for s in held] for d in held_frames]);fulltruth=np.empty((4,11,121));fulltruth[:,ti]=Y;fulltruth[:,hi]=Yheld;interp=np.array([np.array([np.interp(allst,train,Y[j,:,k]) for k in range(121)]).T for j in range(4)]);np.savez_compressed(O/'EVALUATION_TRUTH_AND_BASELINE.npz',truth_mm=fulltruth,interpolation_mm=interp,train_indices=ti,held_indices=hi);metrics=[];stationrows=[]
 for name,arr in list(pred.items())+[('longitudinal_interpolation',interp)]:
  for j in [1,2,3]:
   error=arr[j]-fulltruth[j];trainmax=float(abs(error[ti]).max());heldrmse=float(np.sqrt(np.mean(error[hi]**2)));metrics.append(dict(model=name,survey=dates[j],training_profile_RMSE_mm=float(np.sqrt(np.mean(error[ti]**2))),training_max_error_mm=trainmax,withheld_profile_RMSE_mm=heldrmse,withheld_MAE_mm=float(np.mean(abs(error[hi]))),withheld_max_error_mm=float(abs(error[hi]).max()),full_visit_observed_wire_mm=wire(fulltruth[j],allst,dates[j]),full_visit_estimated_wire_mm=wire(arr[j],allst,dates[j]),full_visit_wire_error_mm=wire(arr[j],allst,dates[j])-wire(fulltruth[j],allst,dates[j])))
   for i,s in enumerate(allst):stationrows.append(dict(model=name,survey=dates[j],station_m=s,role='withheld' if i in hi else 'fit',profile_RMSE_mm=float(np.sqrt(np.mean(error[i]**2))),observed_wire_max_mm=wire_reference_depths(SX,-fulltruth[j,i])['MAX'],estimated_wire_max_mm=wire_reference_depths(SX,-arr[j,i])['MAX']))
 pd.DataFrame(metrics).to_csv(O/'SPATIAL_EVALUATION.csv',index=False);pd.DataFrame(stationrows).to_csv(O/'STATION_EVALUATION.csv',index=False)
 fig,axes=plt.subplots(3,4,figsize=(14,9),layout='constrained');primary_arr=pred[primary]
 for i,(s,ax) in enumerate(zip(allst,axes.ravel())):
  ax.plot(SX,fulltruth[3,i],color='black',label='Measured 1996');ax.plot(SX,primary_arr[3,i],color='#de6b24',label='3D transient result');ax.plot(SX,interp[3,i],color='#218b70',ls='--',label='Spatial interpolation');ax.set(title=f'{s:.1f} m | {"WITHHELD" if i in hi else "FIT"}',xlabel='Across lane (m)',ylabel='Depth below chord (mm)');ax.invert_yaxis();ax.grid(alpha=.2)
 axes.ravel()[0].legend(fontsize=7);axes.ravel()[-1].axis('off');fig.suptitle('One continuous3D body | 1996 reconstruction with five excluded stations');fig.savefig(O/'ALL_11_STATION_COMPARISON.png',dpi=170);plt.close(fig)
 # Surface plotted from genuine fine-mesh nodal displacements, not fitted profile samples.
 snap=np.load(O/'PRIMARY_FINE_STATE_SURVEY4.npz');u=snap['u'];surface=fine.initial_surface_mm+1000*((u-snap['u_reference'])[3*fine.top+2].reshape(fine.ny+1,fine.nx+1));xx,yy=np.meshgrid(fine.x,fine.y);fig=plt.figure(figsize=(11,5),layout='constrained');ax=fig.add_subplot(111,projection='3d');ax.plot_surface(yy,xx,-surface,cmap='viridis',linewidth=.15,edgecolor='#777',alpha=.9);ax.set(xlabel='Along section (m)',ylabel='Across road (m)',zlabel='Elevation (mm)',title='Fine 3D surface: continuous body, true computed nodal field\nRelative to initial equilibrium; reference saved in state files');ax.set_xlim(0,152.4);fig.savefig(O/'CONTINUOUS_3D_SURFACE.png',dpi=170);plt.close(fig)
 eligibility={}
 for scene in C['scenarios']:
  rr=[r for r in final if r['scene']==scene['id']];rows=[c for c in checks if c['scene']==scene['id'] and c['pair']=='mesh1_2'];eligibility[scene['id']]=dict(balance_pass=all(r['result']['checks']['pass'] for r in rr),mesh_pass=all(c['profile_pass'] and c['internal_norms_pass'] for c in rows),time_pass=(all(c['profile_pass'] and c['internal_norms_pass'] for c in checks if c['scene']==primary and c['pair']=='dt125_0625') if scene['id']==primary else None))
 df=pd.DataFrame(metrics);summary=dict(primary_scenario=primary,inverse_evaluations=call_count,extra_sensitivity_simulations=7,mesh_info=meshinfo,eligibility=eligibility,primary_final_metrics=df[(df.model==primary)&(df.survey==dates[3])].to_dict('records')[0],interpolation_final_metrics=df[(df.model=='longitudinal_interpolation')&(df.survey==dates[3])].to_dict('records')[0],primary_local_condition_number=float(sv[0]/max(sv[-1],1e-30)),wall_seconds=time.monotonic()-START,observationally_unique=False,physical_calibration=False,continuous_3D=True,complete_constitutive_time_integration=True,moving_wheels=False,compatibility=[dict(scene=s['id'],maximum_training_error_mm=float(df[(df.model==s['id'])].training_max_error_mm.max()),passed_bands_mm=[e for e in [1,2,4,8] if float(df[df.model==s['id']].training_max_error_mm.max())<=e]) for s in C['scenarios']]);save(O/'SUMMARY.json',summary);save(O/'FIT_HISTORY.json',evaluations);print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':main()
