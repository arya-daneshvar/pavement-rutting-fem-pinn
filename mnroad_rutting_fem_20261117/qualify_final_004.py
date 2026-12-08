"""Successor qualification. All original 2%/1e-8 gates are unchanged."""
from pathlib import Path
import json,time,resource
import numpy as np
import pandas as pd
import fem_contact_physical as f
from qualify import points,rel,seal
P=Path(__file__).resolve().parent

def main():
 out=P/'qualification_004';out.mkdir(exist_ok=True);cfgs=json.loads((P/'inputs/materials.json').read_text());comp=[];algebra=[]
 temps=[-9.,21.1,54.4];grids=[(2,1536),(3,1536),(3,3072)]
 for cfg in cfgs:
  pts,group=points(cfg);x=np.linspace(-1.8288,1.8288,1201);cases={}
  for level,extent in grids:
   m=f.Mesh(cfg,level,extent);ref=m.operator(21.1)
   for T in temps:
    name=f"{cfg['section']}_L{level}_D{extent}_T{T:g}";path=out/(name+'.npz')
    if path.exists():
     d=np.load(path);cases[level,extent,T]={k:d[k] for k in d.files};continue
    t=time.monotonic();k=f.kernel(m,T,ref);arr=dict(points=pts,group=group,x=x)
    for phase,u in [('load',k['loaded']),('permanent',k['permanent'])]:
     if phase=='load':
      disp,strain,ids=m.query(u,pts);stress=np.einsum('nij,nj->ni',k['loaded_C'][ids],strain)
     else:disp,strain,stress=ref.fields(u,pts,k['loaded'])
     disp-=m.query(u,np.array([[-1.8288,0.]]))[0][0]
     surf=m.query(u,np.c_[x,np.zeros(len(x))])[0][:,1];surf-=surf[0]
     for key,value in [('u',disp),('strain',strain),('stress',stress),('surface',surf)]:arr[phase+'_'+key]=value
    arr['rut_m']=f.scalar(m,k['permanent']);np.savez_compressed(path,**arr);cases[level,extent,T]=arr
    algebra.append(dict(case=name,nd=m.nd,elements=m.nel,seconds=time.monotonic()-t,max_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,checks=k['checks']))
    (out/'ALGEBRA.json').write_text(json.dumps(algebra,indent=2));print(name,round(time.monotonic()-t,2),arr['rut_m'],flush=True)
    del k
   del m,ref
  for T in temps:
   for tag,a,b in [('mesh_required',(2,1536,T),(3,1536,T)),('domain_required',(3,1536,T),(3,3072,T))]:
    A,B=cases[a],cases[b]
    for phase in ['load','permanent']:
     for quantity in ['u','strain','stress']:
      for g in np.unique(group):
       key=phase+'_'+quantity;err=rel(A[key][group==g],B[key][group==g]);comp.append(dict(section=cfg['section'],T=T,comparison=tag,phase=phase,quantity=quantity,region=f'layer_{g}',relative=err,pass_gate=err<=.02))
     key=phase+'_surface';err=rel(A[key],B[key]);comp.append(dict(section=cfg['section'],T=T,comparison=tag,phase=phase,quantity='surface',region='lane',relative=err,pass_gate=err<=.02))
    err=rel(A['rut_m'],B['rut_m']);comp.append(dict(section=cfg['section'],T=T,comparison=tag,phase='permanent',quantity='straightedge',region='wheelpaths',relative=err,pass_gate=err<=.02))
  pd.DataFrame(comp).to_csv(out/'CONVERGENCE.csv',index=False)
 a=pd.DataFrame(comp);passed=bool(a.pass_gate.all());bench=json.loads((P/'qualification_001/DECISION.json').read_text())['benchmarks']
 decision=dict(numerical_pass=passed,required_comparisons=len(a),failed_required_comparisons=a[~a.pass_gate].to_dict('records'),max_required_relative=float(a.relative.max()),inherited_shape_and_halfspace_benchmarks=bench,source_integration='exact negative-strain eta intervals, 16-point xi Gauss',solver='translation-stable physical force refinement and retained high/low displacements',scope='specific Q9 loaded/unloaded unit kernels and four material stacks at cold/reference/hot temperatures; no field or irreversible material validation',sources={p.name:seal(p) for p in [P/'fem_contact.py',P/'fem_contact_physical.py',P/'qualify_final.py',P/'inputs/materials.json']})
 (out/'DECISION.json').write_text(json.dumps(decision,indent=2));print('numerical_pass',passed,'max',a.relative.max(),flush=True)
 if passed:(P/'NUMERICAL_SELECTION.json').write_text(json.dumps(dict(level=3,extent=3072,qualification='qualification_004'),indent=2))

if __name__=='__main__':main()
