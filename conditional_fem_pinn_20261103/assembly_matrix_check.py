"""Reproducible independent original-Q4 versus analytic-array assembly check."""
from pathlib import Path
import importlib.util,json,time,hashlib
import numpy as np
import fem
H=Path(__file__).resolve().parent
def main():
 out=H/'ASSEMBLER_EQUIVALENCE_REPLAY.json'
 if out.exists():raise FileExistsError(out)
 source=H.parent/'conditional_fem_pinn_20261102/fem.py'
 spec=importlib.util.spec_from_file_location('preserved_q4',source);old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
 records=[]
 for nx,nz in [(36,3),(72,6)]:
  sols=[];times=[]
  for module in [old,fem]:
   start=time.time();sols.append(module.solve(nx_lane=nx,nz_layer=nz,width=14.4,depth=8.));times.append(time.time()-start)
  a,b=sols;delta=a['K']-b['K'];rel=float(np.linalg.norm(delta.data)/np.linalg.norm(a['K'].data));error=float(np.max(abs(a['u']-b['u'])))
  assert rel<1e-10 and error<1e-10
  records.append(dict(nx=nx,nz=nz,K_relative_difference=rel,max_displacement_difference_m=error,scalar_difference_mm=float(np.max(abs(a['scalar']-b['scalar']))),old_seconds=times[0],new_seconds=times[1]))
 result=dict(all_pass=True,records=records,old_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),new_source_sha256=hashlib.sha256((H/'fem.py').read_bytes()).hexdigest())
 out.write_text(json.dumps(result,indent=2))
 if not (H/'ASSEMBLER_EQUIVALENCE.json').exists():(H/'ASSEMBLER_EQUIVALENCE.json').write_text(json.dumps(records,indent=2))
 print(json.dumps(result,indent=2))
if __name__=='__main__':main()
