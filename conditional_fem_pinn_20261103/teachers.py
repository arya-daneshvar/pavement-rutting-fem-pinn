"""Per-cycle numerical gates followed by conditional teacher promotion.

Resume only completed cases in this same run; never overwrite case artifacts.
"""
from pathlib import Path
import json,sys,hashlib,time
import numpy as np
import pandas as pd
from scipy.sparse import save_npz
from fem import solve,wire
H=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 out=H/(sys.argv[1] if len(sys.argv)>1 else 'teachers_001');out.mkdir(exist_ok=True)
 source=H/'cohort_002/ELIGIBLE_ROWS.csv';d=pd.read_csv(source)
 seal={str(p.relative_to(H)):sha(p) for p in [source,H/'fem.py',H/'teachers.py',H/'PROTOCOL.md',H/'AMENDMENT_01.md',H/'AMENDMENT_02_COUNTS.md',H/'AMENDMENT_03_ASSEMBLY.md']}
 if (out/'SOURCE_SEAL.json').exists():assert json.loads((out/'SOURCE_SEAL.json').read_text())==seal
 else:(out/'SOURCE_SEAL.json').write_text(json.dumps(seal,indent=2))
 all_status=[]
 for sid,g in d.groupby('section_id',sort=True):
  folder=out/sid
  if (folder/'STATUS.json').exists():all_status.append(json.loads((folder/'STATUS.json').read_text()));continue
  folder.mkdir(exist_ok=False);start=time.time();r=g.iloc[0]
  kw=dict(h=r.ac_thickness_mm/1000,b=r.base_thickness_mm/1000,E=(r.E_ac_ref_MPa,r.E_base_MPa,r.E_subgrade_MPa))
  scales=(g.assumed_N/1e6)**.4791*(g.assumed_T_F/100)**1.5606;scale=float(scales.max());records=[]
  def run(nx,nz,width,depth):
   s=solve(**kw,nx_lane=nx,nz_layer=nz,width=width,depth=depth)
   records.append(dict(nx=nx,nz=nz,width=width,depth=depth,LLH_mm=s['scalar'][0],RLH_mm=s['scalar'][1],Y_mm=s['scalar'][2],residual=s['residual']))
   pd.DataFrame(records).to_csv(folder/'NUMERICS.csv',index=False)
   return s
  def converged(a,b):return bool(np.all(abs(a['scalar']-b['scalar'])*scale<=np.maximum(.02,.02*abs(b['scalar'])*scale)))
  domains=[(14.4,8.),(21.6,12.),(28.8,16.)];ds=[]
  for width,depth in domains:ds.append(run(144,12,width,depth))
  domain_pass=converged(ds[-2],ds[-1])
  if not domain_pass:
   domains.append((43.2,24.));ds.append(run(144,12,*domains[-1]));domain_pass=converged(ds[-2],ds[-1])
  fine=run(288,24,*domains[-1]);mesh_pass=converged(ds[-1],fine)
  if not mesh_pass:
   finer=run(432,36,*domains[-1]);mesh_pass=converged(fine,finer);fine=finer
  equilibrium=max(q['residual'] for q in records)<1e-8
  status=dict(section_id=sid,physical_id=r.physical_id,section_role=r.section_role,rows=len(g),domain_pass=domain_pass,mesh_pass=mesh_pass,equilibrium_pass=equilibrium,max_exposure_scale=scale,teacher_qualified=bool(domain_pass and mesh_pass and equilibrium),domain=domains[-1],seconds=time.time()-start)
  if status['teacher_qualified']:
   # Only now promote a field. Unit N=1e6,T=100F, k_z=1.
   np.savez_compressed(folder/'TEACHER.npz',nodes=fine['nodes'],u_m=fine['u'],x=fine['x'],scalar_mm=fine['scalar'],elastic_m=fine['elastic'])
   # A coarser system provides a weak residual, not numerical ground truth.
   weak=run(36,3,*domains[-1]);save_npz(folder/'WEAK_K.npz',weak['K'])
   np.savez_compressed(folder/'WEAK.npz',nodes=weak['nodes'],f=weak['f'],free=weak['free'])
  (folder/'STATUS.json').write_text(json.dumps(status,indent=2));all_status.append(status)
  pd.DataFrame(all_status).to_csv(out/'STATUS.csv',index=False);print(status,flush=True)
 pd.DataFrame(all_status).to_csv(out/'STATUS.csv',index=False)
 print('finished',len(all_status),flush=True)
if __name__=='__main__':main()
