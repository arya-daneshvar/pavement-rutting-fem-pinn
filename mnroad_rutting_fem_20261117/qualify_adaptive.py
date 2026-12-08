"""Resolve failed numerical comparisons with a further reference refinement.

The production L3/D6144 grid is checked against a finer mesh/domain wherever
the preceding comparison failed. No field depths or fitting are read.
"""
from pathlib import Path
import json,time,resource
import numpy as np
import pandas as pd
import fem_contact_physical as f
from qualify import points,rel,seal
P=Path(__file__).resolve().parent

def main():
 prior=P/'qualification_005';out=P/'qualification_006';out.mkdir(exist_ok=True)
 cfgs={c['section']:c for c in json.loads((P/'inputs/materials.json').read_text())};a=pd.read_csv(prior/'CONVERGENCE.csv');a['case_a']='';a['case_b']='';algebra=[]
 for i,r in a.iterrows():
  pair=[(2,1536),(3,1536)] if r.comparison=='mesh_required' else [(3,3072),(3,6144)]
  names=[]
  for level,extent in pair:
   name=f"{r.section}_L{level}_D{extent}_T{r['T']:g}.npz";p=prior/name
   if not p.exists():p=P/'qualification_004'/name
   names.append(str(p.relative_to(P)))
  a.loc[i,'case_a']=names[0];a.loc[i,'case_b']=names[1]
 failed=a[~a.pass_gate][['section','T','comparison']].drop_duplicates()
 for r in failed.itertuples():
  cfg=cfgs[r.section];level,extent=(4,1536) if r.comparison=='mesh_required' else (3,12288)
  source=prior/f'{r.section}_L3_D{1536 if r.comparison=="mesh_required" else 6144}_T{r.T:g}.npz'
  if not source.exists():source=P/'qualification_004'/source.name
  name=f'{r.section}_L{level}_D{extent}_T{r.T:g}';path=out/(name+'.npz');pts,groups=points(cfg);x=np.linspace(-1.8288,1.8288,1201)
  if path.exists():
   d=np.load(path);B={key:d[key] for key in d.files}
  else:
   t=time.monotonic();m=f.Mesh(cfg,level,extent);ref=m.operator(21.1);k=f.kernel(m,r.T,ref);B=dict(points=pts,group=groups,x=x)
   for phase,u in [('load',k['loaded']),('permanent',k['permanent'])]:
    if phase=='load':
     disp,strain,ids=m.query(u,pts);stress=np.einsum('nij,nj->ni',k['loaded_C'][ids],strain)
    else:disp,strain,stress=ref.fields(u,pts,k['loaded'])
    disp-=m.query(u,np.array([[-1.8288,0.]]))[0][0];surf=m.query(u,np.c_[x,np.zeros(len(x))])[0][:,1];surf-=surf[0]
    for key,value in [('u',disp),('strain',strain),('stress',stress),('surface',surf)]:B[phase+'_'+key]=value
   B['rut_m']=f.scalar(m,k['permanent']);np.savez_compressed(path,**B)
   algebra.append(dict(case=name,nd=m.nd,elements=m.nel,seconds=time.monotonic()-t,max_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,checks=k['checks']));(out/'ALGEBRA.json').write_text(json.dumps(algebra,indent=2));print(name,round(time.monotonic()-t,2),flush=True)
   del k,m,ref
  d=np.load(source);A={key:d[key] for key in d.files}
  mask=(a.section==r.section)&(a['T']==r.T)&(a.comparison==r.comparison)
  for i,row in a[mask].iterrows():
   key='rut_m' if row.quantity=='straightedge' else row.phase+'_'+row.quantity
   left,right=A[key],B[key]
   if row.region.startswith('layer_'):g=int(row.region.split('_')[-1]);left=left[groups==g];right=right[groups==g]
   value=rel(left,right);a.loc[i,['relative','pass_gate','case_a','case_b']]=[value,value<=.02,str(source.relative_to(P)),str(path.relative_to(P))]
 a.to_csv(out/'CONVERGENCE.csv',index=False);previous=json.loads((prior/'DECISION.json').read_text());passed=bool(a.pass_gate.all() and previous['independent_benchmarks']['pass_gate'])
 decision=dict(numerical_pass=passed,required_comparisons=len(a),failed_required_comparisons=a[~a.pass_gate].to_dict('records'),max_required_relative=float(a.relative.max()),independent_benchmarks=previous['independent_benchmarks'],production_grid='L3/D6144; failed predecessor comparisons are replaced by further-reference checks of that chosen grid, retaining 2% limits',additional_reference_cases=failed.to_dict('records'),scope=previous['scope'],sources={p.name:seal(p) for p in [P/'fem_contact.py',P/'fem_contact_physical.py',P/'qualify_final_004.py',P/'qualify_domain_extension.py',P/'qualify_adaptive.py',P/'inputs/materials.json']},basis_hashes=previous['basis_hashes'],basis_qualification='qualification_005',algebra_qualifications=['qualification_004','qualification_005','qualification_006'])
 (out/'DECISION.json').write_text(json.dumps(decision,indent=2));print('numerical_pass',passed,'max',a.relative.max(),flush=True)
 if passed:(P/'NUMERICAL_SELECTION.json').write_text(json.dumps(dict(level=3,extent=6144,qualification='qualification_006',basis_qualification='qualification_005'),indent=2))

if __name__=='__main__':main()
