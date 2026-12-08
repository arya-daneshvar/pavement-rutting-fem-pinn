from pathlib import Path
import json,time
import numpy as np
import fem_physical as f
from qualify import points,rel
P=Path(__file__).resolve().parent;cfg=json.loads((P/'inputs/materials.json').read_text())[0];pts,g=points(cfg);cases={};x=np.linspace(-1.8288,1.8288,1201)
for level,extent in [(2,384),(2,768),(2,1536)]:
 t=time.time();m=f.Mesh(cfg,level,extent);print('start',level,extent,m.nd,m.nel,flush=True);ref=m.operator(21.1);k=f.kernel(m,21.1,ref);arr={}
 for phase,u in [('load',k['loaded']),('permanent',k['permanent'])]:
  d,e,s=ref.fields(u,pts,None if phase=='load' else k['loaded']);d-=m.query(u,np.array([[-1.8288,0.]]))[0][0];w=m.query(u,np.c_[x,np.zeros(len(x))])[0][:,1];w-=w[0]
  for key,val in [('u',d),('strain',e),('stress',s),('surface',w)]:arr[phase+'_'+key]=val
 arr['rut']=f.scalar(m,k['permanent']);cases[(level,extent)]=arr
 np.savez_compressed(P/f'probe_physical_L{level}_D{extent}.npz',**arr)
 print('done',level,extent,time.time()-t,arr['rut'],flush=True)
 del m,ref,k
for a,b in [((2,384),(2,768)),((2,768),(2,1536))]:
 for key in cases[a]:
  if key.endswith(('strain','stress','u')):
   print(a,b,key,[round(rel(cases[a][key][g==i],cases[b][key][g==i]),5) for i in np.unique(g)],flush=True)
  else:print(a,b,key,rel(cases[a][key],cases[b][key]),flush=True)
