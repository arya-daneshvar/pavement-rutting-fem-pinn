"""Bounded spatial qualification of synthetic full-body retained-state histories."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import sys,json,time,subprocess,re,hashlib
import numpy as np
import pandas as pd
from transverse_fourier_wheelmesh import Model,constitutive,BOUNDS
from modal_history_variational import History
from native_profile_operator import observe
P=Path(__file__).resolve().parent;OUT=P/'modal_history_spatial_006_wheelmesh'
def child(level,width,depth,mode):
 tag=f'M{mode}_L{level}_W{width}_D{depth}';start=time.monotonic()
 E=np.asarray(json.loads((P/'fwd_inputs_001/MATERIALS.json').read_text())['2018-04-24'])*1e6;C=constitutive(E)
 m=Model(level,width,depth,k=2*np.pi*mode/152.4);eta=np.r_[np.full(5,1e11),np.inf,np.inf];h=History(m,C,eta,10*eta,'synthetic clock unit')
 xs=np.linspace(-.3,3.6,31);zs=[];layers=[]
 for l,(a,b) in enumerate(zip(np.r_[BOUNDS,2.][:-1],np.r_[BOUNDS,2.][1:])):
  zs.extend(a+np.array([.17,.43,.79])*(b-a));layers.extend([l]*3)
 xx,zz=np.meshgrid(xs,zs);points=np.c_[xx.ravel(),zz.ravel()];query_layers=np.repeat(layers,len(xs));x=np.linspace(0,3.3,166)
 snapshots=[];surfaces=[];raw=[];references=[]
 def snapshot():
  f=h.fields(points);pp=np.array([h.permanent_at(xx,zz,ll) for (xx,zz),ll in zip(points,query_layers)])
  reference=h.fields(np.array([[0.,0.]]))[0,:3];raw.append(f.copy());references.append(reference)
  if mode==0:f[:,:3]-=reference
  snapshots.append(np.c_[f,pp]);surfaces.append(observe(m,h.u,x))
 force=m.load();h.jump(force)
 for i in range(16):h.step(10/16)
 h.jump(np.zeros(m.nd));snapshot()
 for i in range(32):h.step(10/16)
 snapshot();h.jump(force)
 for i in range(16):h.step(10/16)
 h.jump(np.zeros(m.nd));snapshot()
 np.savez_compressed(OUT/f'{tag}.npz',points=points,layers=query_layers,fields=np.stack(snapshots),raw_fields=np.stack(raw),references=np.stack(references),x=x,surface_up_mm=np.stack(surfaces))
 record=dict(case=tag,seconds=time.monotonic()-start,DOF=m.nd,elements=len(m.e),records=h.records,synthetic_only=True,field_validation=False)
 (OUT/f'{tag}.json').write_text(json.dumps(record,indent=2));print(json.dumps(dict(case=tag,seconds=record['seconds'],DOF=m.nd)),flush=True)
def compare(a,b,kind):
 A=np.load(OUT/f'{a}.npz');B=np.load(OUT/f'{b}.npz');rows=[]
 for phase in range(3):
  for region,mask in [('all',np.ones(len(B['points']),bool))]+[(f'layer_{7-l}',B['layers']==l) for l in range(7)]:
   for name,sl in [('displacement',slice(0,3)),('strain',slice(3,9)),('stress',slice(9,15)),('permanent_strain',slice(15,21))]:
    aa=A['fields'][phase,mask,sl];bb=B['fields'][phase,mask,sl];r=float(np.linalg.norm(aa-bb)/max(np.linalg.norm(bb),1e-20))
    rows.append(dict(comparison=kind,phase=phase,region=region,quantity=name,relative_L2=r,passed=r<=.02))
  aa=A['surface_up_mm'][phase];bb=B['surface_up_mm'][phase];r=float(np.linalg.norm(aa-bb)/max(np.linalg.norm(bb),1e-20));delta=float(max(abs(aa-bb)))
  rows.append(dict(comparison=kind,phase=phase,region='surface',quantity='surface',relative_L2=r,max_absolute_mm=delta,passed=r<=.02 and delta<=.05))
 return rows

def main():
 for f in ['NATIVE_MODAL_VERIFICATION.json','modal_history_tensor_001/VERIFICATION.json','factor_release_002/VERIFICATION.json','transverse_wheelmesh_equivalence_001/VERIFICATION.json','modal_history_smoke_002/VERIFICATION.json','modal_history_singlefactor_equivalence_001/VERIFICATION.json']:
  assert json.loads((P/f).read_text())['passed']
 OUT.mkdir(exist_ok=False);plan=[(2,96,64),(0,96,64),(1,96,64),(2,192,128),(2,384,256)]
 protocol=dict(mesh_justification='Nested transverse grid with0.12m base spacing in fixed synthetic wheel bands0.32..1.28m and2.02..2.98m, at most0.16m elsewhere; chosen after same-version synthetic history stress/strain mesh gate failed, no measured outcomes used',scope='synthetic full-body Maxwell history, load10/rest20/reload10, unloaded snapshots after first load, rest and final load',modes=[0,1],cases=plan,steps_per_loaded_interval=16,eta_AC_Pa_clock=1e11,kappa_over_eta=10.,clock='synthetic unit; not measured traffic or physical time',material='2018 conditional lab stiffness; elastic foundation; zero initial state assumed',datum='mode0 fixed reference x0,z0, mode1 raw; predicted native laser averaging and endpoint normalization',state_query='element-local tensor interpolation of GP state, exact biquadratic space for this linear update, no stress smoothing',gates=dict(relative_L2=.02,surface_absolute_mm=.05,force_constitutive_energy=1e-8),resource=dict(RSS_GiB=3.,swap_growth_MiB=128.,wall_seconds_per_case=600),resource_justification='Fixes proven dynamic solver-class factor retention; matrix release verified immediate without GC and numerical responses bitwise identical. Original3GiB RSS/128MiB global-swap limits retained; fine64-step histories have a bounded600s wall cap. Fine case scheduled first.',stop='complete current mode diagnostics unless a child fails a numerical or resource gate; then stop before later modes and all field fits',source_sha256={f:hashlib.sha256((P/f).read_bytes()).hexdigest() for f in [Path(__file__).name,'modal_history_variational.py','transverse_fourier_wheelmesh.py','maxwell_state.py','native_profile_operator.py']},measured_elevations_used=False)
 (OUT/'PROTOCOL_BEFORE_RUN.json').write_text(json.dumps(protocol,indent=2));ledger=[];rows=[];complete=[]
 for mode in [0,1]:
  for level,width,depth in plan:
   tag=f'M{mode}_L{level}_W{width}_D{depth}'
   with (OUT/f'{tag}.log').open('w') as log:
    p=subprocess.Popen([sys.executable,__file__,'--child',str(level),str(width),str(depth),str(mode)],stdout=log,stderr=subprocess.STDOUT)
    start=time.monotonic();peak=0;reason=None;swap0=float(re.search(r'used = ([0-9.]+)M',subprocess.check_output(['sysctl','vm.swapusage'],text=True)).group(1))
    while p.poll() is None:
     rss=subprocess.run(['ps','-o','rss=','-p',str(p.pid)],capture_output=True,text=True).stdout.strip()
     if rss:peak=max(peak,int(rss)*1024)
     swap=float(re.search(r'used = ([0-9.]+)M',subprocess.check_output(['sysctl','vm.swapusage'],text=True)).group(1))
     if peak>3*1024**3:reason='RSS cap'
     if swap-swap0>128:reason='swap growth cap'
     if time.monotonic()-start>600:reason='wall cap'
     if reason:
      p.terminate()
      try:p.wait(timeout=5)
      except subprocess.TimeoutExpired:p.kill();p.wait()
      break
     time.sleep(.3)
   ledger.append(dict(case=tag,pid=p.pid,exit_code=p.returncode,peak_RSS_bytes=peak,stop_reason=reason));(OUT/'PROCESS_LEDGER.json').write_text(json.dumps(ledger,indent=2))
   if p.returncode:
    (OUT/'DECISION.json').write_text(json.dumps(dict(passed=False,reason=reason or 'child numerical failure',field_profile_fit_allowed=False),indent=2));return
   print(json.dumps(dict(case=tag,completed=True)),flush=True)
  mode_rows=[]
  for a,b,kind in [('L0_W96_D64','L1_W96_D64','mesh_initial_diagnostic'),('L1_W96_D64','L2_W96_D64','mesh_required'),('L2_W96_D64','L2_W192_D128','domain_initial_diagnostic'),('L2_W192_D128','L2_W384_D256','domain_required')]:mode_rows.extend(compare(f'M{mode}_{a}',f'M{mode}_{b}',kind))
  rows.extend([dict(mode=mode,**r) for r in mode_rows]);pd.DataFrame(rows).to_csv(OUT/'CONVERGENCE.csv',index=False)
  passed=all(r['passed'] for r in mode_rows if r['comparison'].endswith('_required'));complete.append(dict(mode=mode,passed=passed))
  if not passed:break
 decision=dict(passed=len(complete)==2 and all(r['passed'] for r in complete),modes=complete,failed_required_rows=[r for r in rows if r['comparison'].endswith('_required') and not r['passed']],scope='synthetic history at one viscosity and step size only',field_profile_fit_allowed=False,material_envelope_qualified=False,fine_grid_time_check_complete=False,measured_elevations_used=False)
 (OUT/'DECISION.json').write_text(json.dumps(decision,indent=2));print(json.dumps(decision),flush=True)
if __name__=='__main__':
 if '--child' in sys.argv:child(*map(int,sys.argv[2:6]))
 else:main()
