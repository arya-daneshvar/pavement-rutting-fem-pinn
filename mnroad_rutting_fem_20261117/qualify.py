"""Numerical gates independent of field rut depths and field multiplier fitting."""
from pathlib import Path
import json,time,hashlib
import numpy as np
import pandas as pd
from scipy.integrate import quad
from fem import Mesh,kernel,scalar,patch_test,straightedge

HERE=Path(__file__).resolve().parent
def seal(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rel(a,b):return float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-30))
def points(cfg):
 p=[];groups=[]
 for k,l in enumerate(cfg['layers']):
  h=l['thickness_m'] if l['type']!='subgrade' else .8
  for zfrac in [.2,.5,.8]:
   for x in [-1.35,-1.13,-.98,-.90,-.82,-.67,-.25,0,.25,.67,.82,.90,.98,1.13,1.35]:
    p.append([x,l['top_m']+zfrac*h]);groups.append(k)
 return np.array(p),np.array(groups)

def benchmark(cfg,out):
 m=Mesh(cfg,1,48);op=m.operator(homogeneous=(3e9,.35));u,es,check=op.solve(m.force)
 x=np.linspace(-1.8,1.8,101);pts=np.c_[x,np.zeros(len(x))]
 w=m.query(u,pts)[0][:,1];w-=w[0]
 def integral(target):
  ans=0.
  for c in [-.9,.9]:
   def f(s):return 700e3*(1+np.cos(np.pi*(s-c)/.15))*np.log(max(abs(target-s),1e-300))
   breaks=[c-.15]+([target] if c-.15<target<c+.15 else [])+[c+.15]
   ans+=sum(quad(f,a,b,epsabs=1e-5,epsrel=1e-11,limit=200)[0] for a,b in zip(breaks[:-1],breaks[1:]))
  return -2*(1-.35**2)/(np.pi*3e9)*ans
 exact=np.array([integral(v) for v in x]);exact-=exact[0]
 pd.DataFrame(dict(x_m=x,fem_relative_w_m=w,green_relative_w_m=exact)).to_csv(out/'HALFSPACE.csv',index=False)
 ep=np.zeros_like(es);ep[:,:,1]=-1e-4
 un,st,ec=op.solve(op.eigen_force(ep),ep)
 expected=1e-4*(48-m.nodes[:,1]);uniform=rel(un[1::2],expected)
 affine_x=np.linspace(-1,1,2001);depth=straightedge(affine_x,affine_x*.02+.004,0,1.8)
 parabola=straightedge(affine_x,.005*(1-affine_x**2),0,2.)
 checks=dict(halfspace_surface_relative=rel(w,exact),uniform_eigenstrain_relative=uniform,straightedge_affine_m=depth,straightedge_parabola_error_m=abs(parabola-.005),patch=patch_test(),loaded=check,uniform_eigenstrain=ec)
 return checks

def main():
 out=HERE/'qualification_001';out.mkdir(exist_ok=True)
 cfgs=json.loads((HERE/'inputs/materials.json').read_text())
 bench=benchmark(cfgs[0],out);print('benchmark',bench,flush=True)
 comparisons=[];algebra=[]
 for cfg in cfgs:
  pts,groups=points(cfg);x=np.linspace(-1.8288,1.8288,1201)
  cases={}
  for level,extent in [(0,24),(1,24),(2,24),(2,48)]:
   m=Mesh(cfg,level,extent);ref=m.operator(21.1)
   for T in [-9.,21.1,54.4]:
    name=f"{cfg['section']}_L{level}_D{extent}_T{T:g}";path=out/(name+'.npz')
    if path.exists():
     data=np.load(path);cases[(level,extent,T)]={k:data[k] for k in data.files};continue
    t=time.monotonic();k=kernel(m,T,ref);op=m.operator(T)
    arr=dict(points=pts,group=groups)
    for phase,u in [('load',k['loaded']),('permanent',k['permanent'])]:
     oper=op if phase=='load' else ref
     disp,strain,stress=oper.fields(u,pts,None if phase=='load' else k['loaded'])
     datum=m.query(u,np.array([[-1.8288,0.]]))[0][0]
     disp-=datum
     surf=m.query(u,np.c_[x,np.zeros(len(x))])[0][:,1];surf-=surf[0]
     arr.update({phase+'_u':disp,phase+'_strain':strain,phase+'_stress':stress,phase+'_surface':surf})
    arr['rut_m']=scalar(m,k['permanent']);arr['x']=x
    np.savez_compressed(path,**arr);cases[(level,extent,T)]=arr
    algebra.append(dict(case=name,nd=m.nd,elements=m.nel,seconds=time.monotonic()-t,checks=k['checks']))
    (out/'ALGEBRA.json').write_text(json.dumps(algebra,indent=2))
    print(name,round(time.monotonic()-t,2),arr['rut_m'],flush=True)
  for T in [-9.,21.1,54.4]:
   for tag,a,b in [('mesh01',(0,24,T),(1,24,T)),('mesh12_required',(1,24,T),(2,24,T)),('domain_required',(2,24,T),(2,48,T))]:
    A,B=cases[a],cases[b]
    for phase in ['load','permanent']:
     for quantity in ['u','strain','stress']:
      for g in np.unique(groups):
       q=phase+'_'+quantity;err=rel(A[q][groups==g],B[q][groups==g]);comparisons.append(dict(section=cfg['section'],T=T,comparison=tag,phase=phase,quantity=quantity,region=f'layer_{g}',relative=err,pass_gate=err<=.02))
     q=phase+'_surface';err=rel(A[q],B[q]);comparisons.append(dict(section=cfg['section'],T=T,comparison=tag,phase=phase,quantity='surface',region='lane',relative=err,pass_gate=err<=.02))
    err=rel(A['rut_m'],B['rut_m']);comparisons.append(dict(section=cfg['section'],T=T,comparison=tag,phase='permanent',quantity='straightedge',region='wheelpaths',relative=err,pass_gate=err<=.02))
  pd.DataFrame(comparisons).to_csv(out/'CONVERGENCE.csv',index=False)
 required=pd.DataFrame(comparisons).query("comparison!='mesh01'")
 passed=bool(required.pass_gate.all() and bench['halfspace_surface_relative']<=.02 and bench['uniform_eigenstrain_relative']<=1e-8 and max(bench['patch'].values())<1e-12 and bench['straightedge_affine_m']<1e-12 and bench['straightedge_parabola_error_m']<1e-8)
 decision=dict(numerical_pass=passed,benchmarks=bench,required_comparisons=len(required),failed_required_comparisons=required[~required.pass_gate].to_dict('records'),max_required_relative=float(required.relative.max()),scope='Q9 plane-strain loaded/unloaded vertical eigenstrain kernels; no constitutive or field validation',sources={p.name:seal(p) for p in [HERE/'fem.py',HERE/'qualify.py',HERE/'inputs/materials.json']})
 (out/'DECISION.json').write_text(json.dumps(decision,indent=2));print(json.dumps(decision,indent=2))

if __name__=='__main__':main()
