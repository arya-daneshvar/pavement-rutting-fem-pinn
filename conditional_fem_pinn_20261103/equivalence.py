"""Replay previously completed full teacher fields after array-assembly change."""
from pathlib import Path
import json,time,hashlib
import numpy as np
import pandas as pd
from fem import solve
H=Path(__file__).resolve().parent;OLD=H.parent/'conditional_fem_pinn_20261102'
def main():
 out=H/'equivalence_001';out.mkdir(exist_ok=False)
 d=pd.read_csv(OLD/'cohort_002/ELIGIBLE_ROWS.csv');status=pd.read_csv(OLD/'teachers_001/STATUS.csv');records=[]
 for sid in status.loc[status.teacher_qualified,'section_id']:
  r=d[d.section_id.eq(sid)].iloc[0];folder=OLD/'teachers_001'/sid;t=np.load(folder/'TEACHER.npz')
  nr=pd.read_csv(folder/'NUMERICS.csv').sort_values('nx').iloc[-1];start=time.time()
  s=solve(h=r.ac_thickness_mm/1000,b=r.base_thickness_mm/1000,E=(r.E_ac_ref_MPa,r.E_base_MPa,r.E_subgrade_MPa),nx_lane=int(nr.nx),nz_layer=int(nr.nz),width=nr.width,depth=nr.depth)
  assert np.array_equal(t['nodes'],s['nodes'])
  error=float(np.max(abs(t['u_m']-s['u'])));scalar=float(np.max(abs(t['scalar_mm']-s['scalar'])))
  assert error<1e-10 and scalar<1e-7
  records.append(dict(section_id=sid,max_displacement_difference_m=error,max_scalar_difference_mm=scalar,new_seconds=time.time()-start));pd.DataFrame(records).to_csv(out/'FULL_FIELD_REPLAY.csv',index=False);print(records[-1],flush=True)
 (out/'DECISION.json').write_text(json.dumps(dict(all_pass=True,previous_teachers_replayed=len(records),source_fem_sha256=hashlib.sha256((H/'fem.py').read_bytes()).hexdigest(),old_fem_sha256=hashlib.sha256((OLD/'fem.py').read_bytes()).hexdigest()),indent=2))
if __name__=='__main__':main()
