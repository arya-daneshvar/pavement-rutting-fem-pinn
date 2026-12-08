"""Retain failed 1536->3072 domain gate; test a new 3072->6144 pair."""
from pathlib import Path
import json,time,resource
import numpy as np
import pandas as pd
import fem_contact_physical as f
from qualify import points,rel,seal
P=Path(__file__).resolve().parent

def main():
 prior=P/'qualification_004';out=P/'qualification_005';out.mkdir(exist_ok=True);cfgs=json.loads((P/'inputs/materials.json').read_text());comp=[];algebra=[]
 old=pd.read_csv(prior/'CONVERGENCE.csv');mesh=old[old.comparison=='mesh_required'].copy()
 for cfg in cfgs:
  pts,group=points(cfg);x=np.linspace(-1.8288,1.8288,1201);m=f.Mesh(cfg,3,6144);ref=m.operator(21.1)
  for T in [-9.,21.1,54.4]:
   name=f"{cfg['section']}_L3_D6144_T{T:g}";path=out/(name+'.npz');t=time.monotonic()
   if path.exists():
    d=np.load(path);arr={key:d[key] for key in d.files}
   else:
    k=f.kernel(m,T,ref);arr=dict(points=pts,group=group,x=x)
    for phase,u in [('load',k['loaded']),('permanent',k['permanent'])]:
     if phase=='load':disp,strain,ids=m.query(u,pts);stress=np.einsum('nij,nj->ni',k['loaded_C'][ids],strain)
     else:disp,strain,stress=ref.fields(u,pts,k['loaded'])
     disp-=m.query(u,np.array([[-1.8288,0.]]))[0][0];surf=m.query(u,np.c_[x,np.zeros(len(x))])[0][:,1];surf-=surf[0]
     for key,value in [('u',disp),('strain',strain),('stress',stress),('surface',surf)]:arr[phase+'_'+key]=value
    arr['rut_m']=f.scalar(m,k['permanent']);np.savez_compressed(path,**arr)
    algebra.append(dict(case=name,nd=m.nd,elements=m.nel,seconds=time.monotonic()-t,max_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,checks=k['checks']));(out/'ALGEBRA.json').write_text(json.dumps(algebra,indent=2));del k
   A=np.load(prior/f"{cfg['section']}_L3_D3072_T{T:g}.npz");B=arr
   for phase in ['load','permanent']:
    for quantity in ['u','strain','stress']:
     for g in np.unique(group):
      key=phase+'_'+quantity;err=rel(A[key][group==g],B[key][group==g]);comp.append(dict(section=cfg['section'],T=T,comparison='domain_required',phase=phase,quantity=quantity,region=f'layer_{g}',relative=err,pass_gate=err<=.02))
    key=phase+'_surface';err=rel(A[key],B[key]);comp.append(dict(section=cfg['section'],T=T,comparison='domain_required',phase=phase,quantity='surface',region='lane',relative=err,pass_gate=err<=.02))
   err=rel(A['rut_m'],B['rut_m']);comp.append(dict(section=cfg['section'],T=T,comparison='domain_required',phase='permanent',quantity='straightedge',region='wheelpaths',relative=err,pass_gate=err<=.02))
   pd.concat([mesh,pd.DataFrame(comp)]).to_csv(out/'CONVERGENCE.csv',index=False);print(name,round(time.monotonic()-t,1),'s',flush=True)
  del m,ref
 a=pd.concat([mesh,pd.DataFrame(comp)],ignore_index=True);extra=json.loads((P/'EXTRA_NUMERICAL.json').read_text());passed=bool(a.pass_gate.all() and extra['pass_gate'])
 decision=dict(numerical_pass=passed,required_comparisons=len(a),failed_required_comparisons=a[~a.pass_gate].to_dict('records'),max_required_relative=float(a.relative.max()),mesh_pair='contact levels 2->3 at D1536 from qualification_004',domain_pair='D3072->D6144 at contact level3',extra_numerical_checks=extra,scope='four stacks and cold/reference/hot Q9 one-way permanent-strain kernels; no material or field validation',sources={p.name:seal(p) for p in [P/'fem_contact.py',P/'fem_contact_physical.py',P/'qualify_final_004.py',P/'qualify_domain_extension.py',P/'inputs/materials.json']})
 (out/'DECISION.json').write_text(json.dumps(decision,indent=2));print('numerical_pass',passed,'max',a.relative.max(),flush=True)
 if passed:(P/'NUMERICAL_SELECTION.json').write_text(json.dumps(dict(level=3,extent=6144,qualification='qualification_005'),indent=2))

if __name__=='__main__':main()
