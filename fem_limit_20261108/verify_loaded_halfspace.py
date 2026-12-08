"""Independent homogeneous loaded-surface benchmark, not a field calibration."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import sys,json,hashlib,time,subprocess,re
import numpy as np
import pandas as pd
from transverse_fourier_wheelmesh import Model,constitutive
from native_profile_operator import observe
from flamant_reference import reference
P=Path(__file__).resolve().parent;OUT=P/'loaded_halfspace_benchmark_001'
def child(width,depth):
 m=Model(1,width,depth,k=0.);E=1e8;nu=.35;C=constitutive(np.full(7,E),np.full(7,nu));start=time.monotonic()
 force=m.load();result=m.solve(m.operator(C),force);x=np.linspace(0,3.3,166)
 predicted=observe(m,result['u'],x);expected,reference_checks=reference(x,E,nu)
 error=predicted-expected;relative=float(np.linalg.norm(error)/np.linalg.norm(expected));absolute=float(max(abs(error)))
 record=dict(width=width,depth=depth,seconds=time.monotonic()-start,relative_surface_L2=relative,max_absolute_error_mm=absolute,checks=result['checks'],diagnostics=result.get('diagnostics',{}),reference_checks=reference_checks,passed=relative<=.02 and absolute<=.05 and max(result['checks'].values())<=1e-8 and reference_checks['load_relative_error']<=1e-12,measured_profiles_used=False,field_validation=False)
 pd.DataFrame(dict(x_m=x,predicted_up_mm=predicted.real,reference_up_mm=expected,error_mm=error.real)).to_csv(OUT/f'W{width}_D{depth}.csv',index=False)
 (OUT/f'W{width}_D{depth}.json').write_text(json.dumps(record,indent=2));print(json.dumps(record),flush=True)
def main():
 assert json.loads((P/'transverse_wheelmesh_equivalence_001/VERIFICATION.json').read_text())['passed']
 OUT.mkdir(exist_ok=False)
 protocol=dict(scope='Homogeneous plane-strain elastic half-space loaded by two smooth pressure strips; independent analytic Green-function reference with analytic box averaging',E_Pa=1e8,nu=.35,level=1,domains=[[96,64],[192,128]],gates=dict(relative_surface=.02,max_absolute_mm=.05,force_energy=1e-8),resource=dict(RSS_GiB=2.,swap_growth_MiB=128.,wall_seconds=180),publication=json.loads((P/'loaded_halfspace_reference_001/REFERENCE.json').read_text()),field_validation=False,source_sha256={f:hashlib.sha256((P/f).read_bytes()).hexdigest() for f in [Path(__file__).name,'transverse_fourier_wheelmesh.py','flamant_reference.py','native_profile_operator.py']})
 (OUT/'PROTOCOL_BEFORE_RUN.json').write_text(json.dumps(protocol,indent=2));ledger=[];records=[]
 for width,depth in protocol['domains']:
  with (OUT/f'W{width}_D{depth}.log').open('w') as log:
   p=subprocess.Popen([sys.executable,__file__,'--child',str(width),str(depth)],stdout=log,stderr=subprocess.STDOUT);start=time.monotonic();peak=0;reason=None;swap0=float(re.search(r'used = ([0-9.]+)M',subprocess.check_output(['sysctl','vm.swapusage'],text=True)).group(1))
   while p.poll() is None:
    rss=subprocess.run(['ps','-o','rss=','-p',str(p.pid)],capture_output=True,text=True).stdout.strip()
    if rss:peak=max(peak,int(rss)*1024)
    swap=float(re.search(r'used = ([0-9.]+)M',subprocess.check_output(['sysctl','vm.swapusage'],text=True)).group(1))
    if peak>2*1024**3:reason='RSS cap'
    if swap-swap0>128:reason='swap growth cap'
    if time.monotonic()-start>180:reason='wall cap'
    if reason:
     p.terminate()
     try:p.wait(timeout=5)
     except subprocess.TimeoutExpired:p.kill();p.wait()
     break
    time.sleep(.3)
  ledger.append(dict(width=width,depth=depth,pid=p.pid,exit_code=p.returncode,peak_RSS_bytes=peak,stop_reason=reason));(OUT/'PROCESS_LEDGER.json').write_text(json.dumps(ledger,indent=2))
  if p.returncode:
   (OUT/'DECISION.json').write_text(json.dumps(dict(passed=False,reason=reason or 'child failure',field_validation=False),indent=2));return
  records.append(json.loads((OUT/f'W{width}_D{depth}.json').read_text()))
  if not records[-1]['passed']:break
 decision=dict(passed=len(records)==2 and all(r['passed'] for r in records),cases=records,scope='Independent homogeneous loaded-surface reference only; does not qualify layered irreversible mechanics or field traffic',field_validation=False)
 (OUT/'DECISION.json').write_text(json.dumps(decision,indent=2));print(json.dumps(decision),flush=True)
if __name__=='__main__':
 if '--child' in sys.argv:child(*map(int,sys.argv[2:4]))
 else:main()
