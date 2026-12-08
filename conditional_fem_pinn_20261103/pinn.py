"""Parametric displacement PINN: FEM field data and sampled weak equilibrium.

No scalar endpoint head, section identity or measured outcome in inference.
"""
from pathlib import Path
import sys,json,hashlib,time
import numpy as np
import pandas as pd
import torch
from scipy.sparse import load_npz
from fem import wire
H=Path(__file__).resolve().parent
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
FEATURES=['ac_thickness_mm','base_thickness_mm','E_ac_ref_MPa','E_base_MPa','E_subgrade_MPa']
SETTINGS=dict(seeds=[17,29,43],width=64,hidden_layers=3,steps=8000,lr=.001,late_lr=.0002,late_step=6000,
 field_points=384,weak_rows=96,weak_weight=.05,displacement_scale_m=.005,
 evaluation='all qualified cases, original frozen section roles and separate later dates',
 endpoint_head=False,outcome_training=False,selection='fixed before fitting; no evaluation-based tuning',
 inference_features=FEATURES,reference_N=1e6,reference_T_F=100.,
 diagnostic_scalar_tolerance_mm=.02,diagnostic_scalar_relative_tolerance=.02,
 diagnostic_surface_relative_L2_tolerance=.02,diagnostic_full_weak_force_relative_tolerance=.02)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def features(r):return np.log(np.array([r[k] for k in FEATURES],float))
class Net(torch.nn.Module):
 def __init__(self,mean,sd,seed):
  super().__init__();torch.manual_seed(seed)
  self.register_buffer('mean',torch.tensor(mean));self.register_buffer('sd',torch.tensor(sd))
  layers=[torch.nn.Linear(7,64),torch.nn.Tanh()]
  for _ in range(2):layers += [torch.nn.Linear(64,64),torch.nn.Tanh()]
  layers += [torch.nn.Linear(64,2)];self.net=torch.nn.Sequential(*layers)
 def forward(self,nodes,feat,width,depth):
  x=nodes[:,0];z=nodes[:,1]
  # Smooth log depth gives near-surface resolution across a deep domain.
  spatial=torch.stack((abs(x)/1.8,torch.log1p(z/.1)/np.log(161)),1)
  cov=((feat-self.mean)/self.sd).expand(len(nodes),-1)
  v=self.net(torch.cat([spatial,cov],1));bottom=1-z/depth
  ux=.005*bottom*(1-(x/(width/2))**2)*(x/1.8)*v[:,0]
  uz=.005*bottom*v[:,1]
  return torch.stack((ux,uz),1)

def load_case(folder,row,rng):
 status=json.loads((folder/'STATUS.json').read_text());t=np.load(folder/'TEACHER.npz')
 n=t['nodes'];u=t['u_m'].reshape(-1,2);h=row.ac_thickness_mm/1000;b=row.base_thickness_mm/1000
 # Fixed, outcome-free sampling reservoir; include lane surface and layers.
 groups=[np.flatnonzero((n[:,1]==0)&(abs(n[:,0])<=1.8+1e-9)),np.flatnonzero(n[:,1]<=h+1e-9),np.flatnonzero((n[:,1]>h)&(n[:,1]<=h+b+1e-9)),np.arange(len(n))]
 ids=np.unique(np.concatenate([rng.choice(g,min(len(g),2048),replace=False) for g in groups]))
 w=np.load(folder/'WEAK.npz');K=load_npz(folder/'WEAK_K.npz').tocsr();free=w['free']
 # Keep force residual rows, with enough surface rows in the reservoir.
 return dict(sid=row.section_id,feat=torch.tensor(features(row)),nodes=torch.tensor(n[ids]),u=torch.tensor(u[ids]),
  surface_x=t['x'],surface_u=t['u_m'].reshape(-1,2)[:len(t['x'])],scalar=t['scalar_mm'],
  weak_nodes=w['nodes'],K=K,f=w['f'],free=free,width=status['domain'][0],depth=status['domain'][1])

def weak_loss(net,c,rng):
 ids=rng.choice(c['free'],min(len(c['free']),SETTINGS['weak_rows']),replace=False)
 A=c['K'][ids];cols=np.unique(A.indices);A=A[:,cols].tocoo()
 # Evaluate all components at involved nodes, then gather involved DOFs.
 nodeids=np.unique(cols//2);mapping={int(v):i for i,v in enumerate(nodeids)}
 dof=np.array([2*mapping[int(j//2)]+j%2 for j in cols])
 nodes=torch.tensor(c['weak_nodes'][nodeids]);u=net(nodes,c['feat'],c['width'],c['depth']).ravel()[torch.tensor(dof)]
 at=torch.sparse_coo_tensor(np.array([A.row,A.col]),A.data,A.shape).coalesce()
 residual=torch.sparse.mm(at,u[:,None]).ravel()-torch.tensor(c['f'][ids])
 # Force normalization fixed from the whole free RHS, never the chosen rows.
 scale=max(float(np.sqrt(np.mean(c['f'][c['free']]**2))),1e-12)
 return torch.mean((residual/scale)**2)

def infer(net,r,x,width,depth):
 # Production surface evaluation depends on inputs + checkpoint only.
 with torch.no_grad():
  u=net(torch.tensor(np.c_[x,np.zeros_like(x)]),torch.tensor(features(r)),width,depth).numpy()
 return u

def main():
 teacher=H/'teachers_001';out=H/(sys.argv[1] if len(sys.argv)>1 else 'pinn_001');out.mkdir(exist_ok=False)
 d=pd.read_csv(H/'cohort_002/ELIGIBLE_ROWS.csv');expected=set(d.section_id)
 statuses=[]
 for sid in sorted(expected):
  p=teacher/sid/'STATUS.json'
  if not p.exists():raise RuntimeError('Teacher pipeline incomplete: '+sid)
  statuses.append(json.loads(p.read_text()))
 status=pd.DataFrame(statuses);qualified=set(status.loc[status.teacher_qualified,'section_id']);d=d[d.section_id.isin(qualified)].copy()
 fit=d[d.evaluation_role.eq('training')].drop_duplicates('section_id')
 if fit.empty:raise RuntimeError('No qualified training cases')
 f=np.stack([features(r) for _,r in fit.iterrows()]);mean=f.mean(0);sd=np.maximum(f.std(0),.05)
 settings=dict(**SETTINGS,training_cycles=fit.section_id.tolist(),qualified_cycles=sorted(qualified),feature_mean=mean.tolist(),feature_sd=sd.tolist(),sources={str(p.relative_to(H)):sha(p) for p in [H/'cohort_002/ELIGIBLE_ROWS.csv',H/'pinn.py',H/'PROTOCOL.md',H/'AMENDMENT_01.md',H/'AMENDMENT_02_COUNTS.md',H/'AMENDMENT_03_ASSEMBLY.md']})
 (out/'SETTINGS_BEFORE_FIT.json').write_text(json.dumps(settings,indent=2))
 rng=np.random.default_rng(20261103);cases=[load_case(teacher/r.section_id,r,rng) for _,r in fit.iterrows()]
 train_records=[];predictions=[];surrogates=[];start=time.time()
 for seed in SETTINGS['seeds']:
  rng=np.random.default_rng(seed);net=Net(mean,sd,seed);opt=torch.optim.Adam(net.parameters(),lr=SETTINGS['lr'])
  for step in range(SETTINGS['steps']):
   if step==SETTINGS['late_step']:
    for pg in opt.param_groups:pg['lr']=SETTINGS['late_lr']
   c=cases[int(rng.integers(len(cases)))];ids=rng.choice(len(c['nodes']),min(len(c['nodes']),SETTINGS['field_points']),replace=False)
   opt.zero_grad();pred=net(c['nodes'][ids],c['feat'],c['width'],c['depth'])
   field=torch.mean(((pred-c['u'][ids])/.005)**2);physics=weak_loss(net,c,rng)
   loss=field+SETTINGS['weak_weight']*physics;loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),10);opt.step()
   if step%200==0:
    rec=dict(seed=seed,step=step,field_loss=float(field.detach()),weak_loss=float(physics.detach()),seconds=time.time()-start);train_records.append(rec)
    pd.DataFrame(train_records).to_csv(out/'TRAINING.csv',index=False);print(rec,flush=True)
  torch.save(dict(state_dict=net.state_dict(),seed=seed,settings=settings),out/f'seed_{seed}.pt')
  # Evaluate without using any labels in model selection or training.
  for sid,g in d.groupby('section_id'):
   folder=teacher/sid;t=np.load(folder/'TEACHER.npz');st=json.loads((folder/'STATUS.json').read_text());r=g.iloc[0]
   x=t['x'];surface=infer(net,r,x,*st['domain']);obs_x=np.linspace(-1.8,1.8,721)
   scalar=wire(obs_x,infer(net,r,obs_x,*st['domain'])[:,1]);true=t['scalar_mm']
   surftruth=t['u_m'].reshape(-1,2)[:len(x)]
   surrogates.append(dict(seed=seed,section_id=sid,section_role=r.section_role,surface_relative_L2=float(np.linalg.norm(surface-surftruth)/max(np.linalg.norm(surftruth),1e-12)),scalar_unit_error_mm=float(scalar[2]-true[2])))
   for _,rr in g.iterrows():
    scale=(rr.assumed_N/1e6)**.4791*(rr.assumed_T_F/100)**1.5606
    predictions.append(dict(row_id=rr.row_id,section_id=sid,physical_id=rr.physical_id,target_date=rr.target_date,section_role=rr.section_role,evaluation_role=rr.evaluation_role,later_date=rr.later_date,seed=seed,**{f'PINN_{k}':float(v*scale) for k,v in zip(['LLH_mm','RLH_mm','Y_mm'],scalar)},**{f'FEM_{k}':float(v*scale) for k,v in zip(['LLH_mm','RLH_mm','Y_mm'],true)}))
  pd.DataFrame(predictions).to_csv(out/'PREDICTIONS.csv',index=False);pd.DataFrame(surrogates).to_csv(out/'SURROGATE_ERRORS.csv',index=False)
 (out/'COMPLETED.json').write_text(json.dumps(dict(seeds=SETTINGS['seeds'],seconds=time.time()-start,qualified_cycles=len(qualified),training_cycles=len(cases)),indent=2))
if __name__=='__main__':main()
