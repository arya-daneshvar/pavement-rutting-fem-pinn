"""Independent depth refinement with the horizontal grid held fixed."""
from pathlib import Path
import json,time,resource
import numpy as np
import pandas as pd
import fem_vertical_physical as f
from qualify import points,rel,seal
P=Path(__file__).resolve().parent

def main():
 prior=P/'qualification_006';out=P/'qualification_007';out.mkdir(exist_ok=True)
 cfgs=json.loads((P/'inputs/materials.json').read_text());a=pd.read_csv(prior/'CONVERGENCE.csv');rows=[];algebra=[]
 for cfg in cfgs:
  pts,groups=points(cfg);x=np.linspace(-1.8288,1.8288,1201);m=f.Mesh(cfg,2,1536);ref=m.operator(21.1)
  for T in cfg['E_temperatures_c']:
   name=f"{cfg['section']}_X2_Z3_D1536_T{T:g}";path=out/(name+'.npz');source=P/'qualification_005'/f"{cfg['section']}_L2_D1536_T{T:g}.npz"
   if not source.exists():source=P/'qualification_004'/source.name
   if path.exists():
    data=np.load(path);B={key:data[key] for key in data.files}
   else:
    t=time.monotonic();k=f.kernel(m,T,ref);B=dict(points=pts,group=groups,x=x)
    for phase,u in [('load',k['loaded']),('permanent',k['permanent'])]:
     if phase=='load':
      disp,strain,ids=m.query(u,pts);stress=np.einsum('nij,nj->ni',k['loaded_C'][ids],strain)
     else:disp,strain,stress=ref.fields(u,pts,k['loaded'])
     disp-=m.query(u,np.array([[-1.8288,0.]]))[0][0];surf=m.query(u,np.c_[x,np.zeros(len(x))])[0][:,1];surf-=surf[0]
     for key,value in [('u',disp),('strain',strain),('stress',stress),('surface',surf)]:B[phase+'_'+key]=value
    B['rut_m']=f.scalar(m,k['permanent']);np.savez_compressed(path,**B)
    algebra.append(dict(case=name,nd=m.nd,elements=m.nel,seconds=time.monotonic()-t,max_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,checks=k['checks']));(out/'ALGEBRA.json').write_text(json.dumps(algebra,indent=2));print(name,round(time.monotonic()-t,2),flush=True);del k
   data=np.load(source);A={key:data[key] for key in data.files}
   for phase in ['load','permanent']:
    for quantity in ['u','strain','stress','surface']:
     key=phase+'_'+quantity
     for g in (np.unique(groups) if quantity!='surface' else [None]):
      left,right=A[key],B[key]
      if g is not None:left=left[groups==g];right=right[groups==g]
      error=rel(left,right);rows.append(dict(section=cfg['section'],T=T,comparison='vertical_required',phase=phase,quantity=quantity,region=f'layer_{g}' if g is not None else 'lane',relative=error,pass_gate=error<=.02,case_a=str(source.relative_to(P)),case_b=str(path.relative_to(P))))
   error=rel(A['rut_m'],B['rut_m']);rows.append(dict(section=cfg['section'],T=T,comparison='vertical_required',phase='permanent',quantity='straightedge',region='wheelpaths',relative=error,pass_gate=error<=.02,case_a=str(source.relative_to(P)),case_b=str(path.relative_to(P))))
  pd.concat([a,pd.DataFrame(rows)],ignore_index=True).to_csv(out/'CONVERGENCE.csv',index=False);del m,ref
 a=pd.concat([a,pd.DataFrame(rows)],ignore_index=True);previous=json.loads((prior/'DECISION.json').read_text());passed=bool(previous['numerical_pass'] and a.pass_gate.all())
 sources=[P/'fem_contact.py',P/'fem_contact_physical.py',P/'fem_vertical_ref.py',P/'fem_vertical_physical.py',P/'qualify_vertical.py',P/'qualify_final_004.py',P/'qualify_domain_extension.py',P/'qualify_adaptive.py',P/'inputs/materials.json']
 decision=dict(previous,numerical_pass=passed,required_comparisons=len(a),failed_required_comparisons=a[~a.pass_gate].to_dict('records'),max_required_relative=float(a.relative.max()),production_grid='X3/Z2/D6144; contact, depth and remote-domain reference comparisons retained separately',sources={p.name:seal(p) for p in sources},algebra_qualifications=['qualification_004','qualification_005','qualification_006','qualification_007'])
 (out/'DECISION.json').write_text(json.dumps(decision,indent=2));print('numerical_pass',passed,'max',a.relative.max(),flush=True)
 if passed:(P/'NUMERICAL_SELECTION.json').write_text(json.dumps(dict(level=3,extent=6144,qualification='qualification_007',basis_qualification='qualification_005'),indent=2))
 else:(P/'NUMERICAL_SELECTION.json').unlink(missing_ok=True)

if __name__=='__main__':main()
