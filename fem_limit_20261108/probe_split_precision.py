"""Isolate nodal-storage precision on the failed largest-domain loaded case."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import json,time,sys,subprocess,re,hashlib
import numpy as np
from transverse_fourier_nocycle import Model,constitutive
P=Path(__file__).resolve().parent;OUT=P/'split_precision_probe_001'
def two_sum(a,b):
 s=a+b;z=s-a;return s,(a-(s-z))+(b-z)
def child():
 start=time.monotonic();E=np.asarray(json.loads((P/'fwd_inputs_001/MATERIALS.json').read_text())['2018-04-24'])*1e6
 m=Model(2,384,256,k=0);C=constitutive(E);op=m.operator(C);force=m.load();base=m.solve(op,force)
 high=base['u'].copy();low=np.zeros_like(high);rows=[];norm=max(np.linalg.norm(force[m.free]),1.)
 for iteration in range(7):
  e1,coords,w=m.gp_fields(high);e2,_,_=m.gp_fields(low);eps=e1+e2
  residual=force-m.rhs(C,eps);relative=float(np.linalg.norm(residual[m.free])/norm)
  rows.append(dict(iteration=iteration,physical_free_equilibrium=relative,max_abs_low=float(abs(low).max())))
  if iteration==6:break
  correction=op['linear_solve'](residual[m.free]);summed,error=two_sum(high[m.free],correction)
  low[m.free]+=error;high[m.free],low[m.free]=two_sum(summed,low[m.free])
 merged=high+low;em,_,_=m.gp_fields(merged);merged_relative=float(np.linalg.norm((force-m.rhs(C,em))[m.free])/norm)
 sigma=np.einsum('eij,eqj->eqi',C[m.layer],eps,optimize=True)
 energy=.5*float(np.real(np.einsum('eqi,eqi,eq->',eps.conj(),sigma,w,optimize=True)))
 work=.5*float(np.real(np.vdot(force,high)+np.vdot(force,low)));energy_error=abs(energy-work)/max(abs(energy),1e-20)
 np.savez_compressed(OUT/'SPLIT_STATE.npz',u_high=high,u_low=low,strain=eps,stress=sigma)
 passed=rows[-1]['physical_free_equilibrium']<=1e-8 and energy_error<=1e-8
 result=dict(passed=bool(passed),scope='one loaded zero-mode largest-domain precision probe only',seconds=time.monotonic()-start,baseline_checks=base['checks'],iterations=rows,merged_double_equilibrium=merged_relative,split_energy_external_work_relative=energy_error,split_storage_required_for_best_residual=bool(merged_relative>rows[-1]['physical_free_equilibrium']*10),full_history_qualified=False,field_profile_fit_allowed=False)
 (OUT/'VERIFICATION.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)
def main():
 OUT.mkdir(exist_ok=False);(OUT/'PROTOCOL_BEFORE_RUN.json').write_text(json.dumps(dict(scope='Precision diagnosis, not a new field teacher',case=dict(level=2,width_m=384,depth_m=256,mode=0),resource=dict(RSS_GiB=3.,swap_growth_MiB=128.,wall_seconds=180),physical_gates=1e-8,source_sha256={f:hashlib.sha256((P/f).read_bytes()).hexdigest() for f in [Path(__file__).name,'transverse_fourier_nocycle.py']},measured_profiles_used=False),indent=2))
 with (OUT/'PROCESS.log').open('w') as log:
  p=subprocess.Popen([sys.executable,__file__,'--child'],stdout=log,stderr=subprocess.STDOUT);start=time.monotonic();peak=0;reason=None;swap0=float(re.search(r'used = ([0-9.]+)M',subprocess.check_output(['sysctl','vm.swapusage'],text=True)).group(1))
  while p.poll() is None:
   rss=subprocess.run(['ps','-o','rss=','-p',str(p.pid)],capture_output=True,text=True).stdout.strip()
   if rss:peak=max(peak,int(rss)*1024)
   swap=float(re.search(r'used = ([0-9.]+)M',subprocess.check_output(['sysctl','vm.swapusage'],text=True)).group(1))
   if peak>3*1024**3:reason='RSS cap'
   if swap-swap0>128:reason='swap growth cap'
   if time.monotonic()-start>180:reason='wall cap'
   if reason:
    p.terminate()
    try:p.wait(timeout=5)
    except subprocess.TimeoutExpired:p.kill();p.wait()
    break
   time.sleep(.3)
 (OUT/'PROCESS.json').write_text(json.dumps(dict(pid=p.pid,exit_code=p.returncode,peak_RSS_bytes=peak,stop_reason=reason),indent=2))
 if p.returncode:(OUT/'DECISION.json').write_text(json.dumps(dict(passed=False,reason=reason or 'child failure'),indent=2))
if __name__=='__main__':
 if '--child' in sys.argv:child()
 else:main()
