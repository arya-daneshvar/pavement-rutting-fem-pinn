"""All five measured-temperature bases; unchanged mesh/domain/force gates."""
from pathlib import Path
import json,time,resource
import numpy as np
import pandas as pd
import fem_contact_physical as f
from qualify import points,rel,seal
P=Path(__file__).resolve().parent

def main():
 prior=P/'qualification_004';out=P/'qualification_005';out.mkdir(exist_ok=True);(out/'basis').mkdir(exist_ok=True)
 cfgs=json.loads((P/'inputs/materials.json').read_text());comp=[];algebra=[]
 for cfg in cfgs:
  pts,group=points(cfg);x=np.linspace(-1.8288,1.8288,1201);cases={}
  for level,extent in [(2,1536),(3,1536),(3,3072),(3,6144)]:
   needed=[]
   for T in cfg['E_temperatures_c']:
    name=f"{cfg['section']}_L{level}_D{extent}_T{T:g}";path=out/(name+'.npz');old=prior/(name+'.npz')
    if path.exists() or old.exists():
     src=path if path.exists() else old;d=np.load(src);cases[level,extent,T]={key:d[key] for key in d.files}
    else:needed.append(T)
   if not needed:continue
   m=f.Mesh(cfg,level,extent);ref=m.operator(21.1)
   for T in needed:
    name=f"{cfg['section']}_L{level}_D{extent}_T{T:g}";path=out/(name+'.npz');t=time.monotonic();k=f.kernel(m,T,ref);arr=dict(points=pts,group=group,x=x)
    for phase,u in [('load',k['loaded']),('permanent',k['permanent'])]:
     if phase=='load':
      disp,strain,ids=m.query(u,pts);stress=np.einsum('nij,nj->ni',k['loaded_C'][ids],strain)
     else:disp,strain,stress=ref.fields(u,pts,k['loaded'])
     disp-=m.query(u,np.array([[-1.8288,0.]]))[0][0];surf=m.query(u,np.c_[x,np.zeros(len(x))])[0][:,1];surf-=surf[0]
     for key,value in [('u',disp),('strain',strain),('stress',stress),('surface',surf)]:arr[phase+'_'+key]=value
    arr['rut_m']=f.scalar(m,k['permanent']);np.savez_compressed(path,**arr);cases[level,extent,T]=arr
    if extent==6144:
     loaded=k['loaded'];permanent=k['permanent']
     np.savez_compressed(out/'basis'/f"{cfg['section']}_T{T:g}.npz",loaded_hi=loaded.high,loaded_lo=loaded.low,permanent_hi=permanent.high,permanent_lo=permanent.low,eigen_force=k['eigen_force'])
    algebra.append(dict(case=name,nd=m.nd,elements=m.nel,seconds=time.monotonic()-t,max_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,checks=k['checks']))
    (out/'ALGEBRA.json').write_text(json.dumps(algebra,indent=2));print(name,round(time.monotonic()-t,2),arr['rut_m'],flush=True);del k
   del m,ref
  for T in cfg['E_temperatures_c']:
   for tag,a,b in [('mesh_required',(2,1536,T),(3,1536,T)),('domain_required',(3,3072,T),(3,6144,T))]:
    A,B=cases[a],cases[b]
    for phase in ['load','permanent']:
     for quantity in ['u','strain','stress']:
      for g in np.unique(group):
       key=phase+'_'+quantity;err=rel(A[key][group==g],B[key][group==g]);comp.append(dict(section=cfg['section'],T=T,comparison=tag,phase=phase,quantity=quantity,region=f'layer_{g}',relative=err,pass_gate=err<=.02))
     key=phase+'_surface';err=rel(A[key],B[key]);comp.append(dict(section=cfg['section'],T=T,comparison=tag,phase=phase,quantity='surface',region='lane',relative=err,pass_gate=err<=.02))
    err=rel(A['rut_m'],B['rut_m']);comp.append(dict(section=cfg['section'],T=T,comparison=tag,phase='permanent',quantity='straightedge',region='wheelpaths',relative=err,pass_gate=err<=.02))
  pd.DataFrame(comp).to_csv(out/'CONVERGENCE.csv',index=False)
 a=pd.DataFrame(comp);extra=json.loads((P/'EXTRA_NUMERICAL.json').read_text());passed=bool(a.pass_gate.all() and extra['pass_gate'])
 files=[P/'fem_contact.py',P/'fem_contact_physical.py',P/'qualify_final_004.py',P/'qualify_domain_extension.py',P/'inputs/materials.json']
 decision=dict(numerical_pass=passed,required_comparisons=len(a),failed_required_comparisons=a[~a.pass_gate].to_dict('records'),max_required_relative=float(a.relative.max()),independent_benchmarks=extra,scope='Q9 unit kernels for four material stacks at all five laboratory temperature knots, loaded/unloaded fields and six-foot straightedge depths; not field or irreversible material validation',sources={p.name:seal(p) for p in files},basis_hashes={p.name:seal(p) for p in (out/'basis').glob('*.npz')})
 (out/'DECISION.json').write_text(json.dumps(decision,indent=2));print('numerical_pass',passed,'max',a.relative.max(),flush=True)
 if passed:(P/'NUMERICAL_SELECTION.json').write_text(json.dumps(dict(level=3,extent=6144,qualification='qualification_005'),indent=2))

if __name__=='__main__':main()
