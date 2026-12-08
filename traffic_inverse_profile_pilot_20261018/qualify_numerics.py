"""Bounded moving-axle qualification; fixed physical samples and no observed outcomes."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import argparse,json,time,resource,gc
import numpy as np,pandas as pd
from scipy.interpolate import RegularGridInterpolator
from runtime import *
from patch_fem import Mesh,Body

def sample(m,state):
 # Fixed common-region volume quadrature, split at measured interfaces.
 out={};sx,sy=np.meshgrid(np.linspace(-1.5,1.5,31),np.linspace(-1,1,9),indexing='ij');surface_points=np.c_[sx.ravel(),sy.ravel()];out['surface_mm']=m.surface(state['u'],surface_points)*1000
 bounds=[0,.05334,.09144,.11684,.18034,.26416,.381,4.];centers=[(a[:-1]+a[1:])/2 for a in [m.z,m.y,m.x]];samples=[];weights=[];layers=[]
 for k,(lo,hi) in enumerate(zip(bounds[:-1],bounds[1:])):
  z=lo+(hi-lo)*(np.arange(3)+.5)/3;zz,yy,xx=np.meshgrid(z,np.linspace(-1,1,7),np.linspace(-1.5,1.5,17),indexing='ij');samples.append(np.c_[zz.ravel(),yy.ravel(),xx.ravel()]);weights.extend([(hi-lo)/3*2/7*3/17]*zz.size);layers.extend([k]*zz.size)
 sample_points=np.concatenate(samples)
 for key in ['stress','strain','p']:
  # Gauss-weighted cell values; same physical sampling protocol on each mesh.
  vals=np.sum(state[key]*m.w[:,:,None],axis=1)/m.w.sum(axis=1)[:,None];vals=vals.reshape(m.nz,m.ny,m.nx,6);interp=RegularGridInterpolator(tuple(centers),vals,bounds_error=False,fill_value=None);out[key]=interp(sample_points)
 out['weights']=np.array(weights);out['layers']=np.array(layers);out['sample_coords_zyx']=sample_points
 return out

def run_case(name,level,dt_multiplier=1.,W=8,L=12,D=4,A=1e-5,coupled=True):
 q=json.loads((O/'PROTOCOL.json').read_text());assert sha(O/'PROTOCOL.json')==(O/'PROTOCOL.sha256').read_text().strip();cfg=q['mesh_levels'][level];start=time.monotonic();outdir=O/'numerics';outdir.mkdir(exist_ok=True)
 print('START',name,cfg,flush=True);m=Mesh(cfg['core_h_m'],cfg['AC_subdivisions'],cfg['unbound_subdivisions'],cfg['subgrade_subdivisions'],W,L,D);props=pd.read_csv(ROOT/'fem_3d_uncalibrated_29_AA01_CN2_20261013/MATERIALS_USED.csv');body=Body(m,props.E_MPa.to_numpy()*1e6,props.nu.to_numpy());print('FACTOR',name,len(m.e),m.nd,body.factor_seconds,flush=True)
 side=np.sqrt(40000/700000);dt=min(side/25/20,np.diff(m.y).min()/25/4)*dt_multiplier
 snapshots,checks=body.passage(dt,A=A,coupled=coupled,output_callback=lambda i,N: print('STEP',name,i,N,flush=True))
 arrays={}
 for endpoint,state in snapshots.items():
  for key,v in sample(m,state).items():arrays[endpoint+'__'+key]=v
 np.savez_compressed(outdir/(name+'_samples.npz'),**arrays)
 np.savez_compressed(outdir/(name+'_state.npz'),nodes=m.nodes,elements=m.e,gauss_coords=m.coords,gauss_weights=m.w,layer=m.layer,**{ep+'__'+k:v for ep,st in snapshots.items() for k,v in st.items()})
 checks.update(name=name,level=level,elements=len(m.e),DOF=m.nd,width_m=W,length_m=L,depth_m=D,wall_seconds=time.monotonic()-start,factor_seconds=body.factor_seconds,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,geometry='flat synthetic local patch',elasticity='fixed historical storage-modulus approximation; no eta transfer',entry_exit_qualified=False,stage='synthetic structural qualification')
 save('numerics/'+name+'.json',checks);record('structural_case','pass_algebraic' if checks['algebraic_pass'] else 'fail_algebraic',case=name,seconds=checks['wall_seconds']);print('DONE',json.dumps(checks),flush=True)

def compare(a,b,kind):
 aa=np.load(O/'numerics'/f'{a}_samples.npz');bb=np.load(O/'numerics'/f'{b}_samples.npz');rows=[]
 for ep in ['peak','loaded_end','unload','recovery']:
  w=bb[ep+'__weights'];layers=bb[ep+'__layers'];coords=bb[ep+'__sample_coords_zyx']
  regions={'common_volume':np.ones(len(w),bool),'contact_band':(abs(coords[:,2]-.9)<.3)&(abs(coords[:,1])<.4),'interface_band':np.min(abs(coords[:,0,None]-np.array([.05334,.09144,.11684,.18034,.26416,.381])),axis=1)<.025}
  regions.update({f'layer_{7-k}':layers==k for k in range(7)})
  for field in ['surface_mm','stress','strain','p']:
   x=aa[ep+'__'+field];y=bb[ep+'__'+field]
   for region,mask in ({'surface':None} if field=='surface_mm' else regions).items():
    if mask is None:err=float(np.sqrt(np.mean((x-y)**2)));scale=float(np.sqrt(np.mean(y*y)));floor=.01
    else:
     if not mask.any():continue
     ww=w[mask,None];err=float(np.sqrt(np.sum(ww*(x[mask]-y[mask])**2)/ww.sum()));scale=float(np.sqrt(np.sum(ww*y[mask]**2)/ww.sum()));floor=1. if field=='stress' else 1e-12
    relative=err/max(scale,floor);passed=relative<=.02 and (field!='surface_mm' or err<=.05)
    rows.append(dict(comparison=kind,coarser=a,finer=b,endpoint=ep,field=field,region=region,difference_RMS=err,reference_RMS=scale,scale_floor=floor,relative=relative,absolute_surface_mm=err if field=='surface_mm' else None,pass_gate=passed))
 return rows
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--protocol');ap.add_argument('--case');ap.add_argument('--level',type=int,default=0);ap.add_argument('--dt-multiplier',type=float,default=1.);ap.add_argument('--width',type=float,default=8);ap.add_argument('--length',type=float,default=12);ap.add_argument('--depth',type=float,default=4);ap.add_argument('--A',type=float,default=1e-5);ap.add_argument('--kernel',action='store_true');args=ap.parse_args()
 if not args.case:ap.error('--case required; bounded orchestration is execute_pilot.py')
 amendment=O/'NUMERICAL_SCHEDULE_AMENDMENT.json'
 if amendment.exists() and args.case in json.loads(amendment.read_text()).get('defer_cases',[]):
  save('numerics/'+args.case+'_deferred.json',{'case':args.case,'status':'deferred_for_finest_mesh_priority','factorizations':0,'trajectories_started':0});print('DEFERRED',args.case,flush=True);raise SystemExit(0)
 run_case(args.case,args.level,args.dt_multiplier,args.width,args.length,args.depth,args.A,not args.kernel)
