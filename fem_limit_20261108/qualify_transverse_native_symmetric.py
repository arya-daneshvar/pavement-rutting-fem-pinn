"""Unloaded synthetic-eigenstrain qualification for the new modal 3D operator."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import sys,json,time,subprocess,hashlib,re
import numpy as np
import pandas as pd
from transverse_fourier_condensed_symmetric import Model,constitutive,BOUNDS,patch_test
HERE=Path(__file__).resolve().parent;OUT=HERE/'transverse_qualification_008_native_symmetric'

def permanent(x,z,layer):
    x=np.asarray(x);z=np.asarray(z);layer=np.asarray(layer)
    amplitude=-.001*(np.exp(-((x-.8)/.3)**2)+np.exp(-((x-2.5)/.3)**2))*np.exp(-z/.2)*(layer<5)
    p=np.zeros((*amplitude.shape,6),complex)
    p[...,0]=-.3*amplitude;p[...,1]=-.3*amplitude;p[...,2]=amplitude
    return p

def child(level,width,depth,mode):
    tag=f'M{mode}_L{level}_W{width}_D{depth}'
    E=np.asarray(json.loads((HERE/'fwd_inputs_001/MATERIALS.json').read_text())['2018-04-24'])*1e6
    m=Model(level,width,depth,k=2*np.pi*mode/152.4);C=constitutive(E);op=m.operator(C)
    _,gp,w=m.gp_fields(np.zeros(m.nd,complex))
    p=permanent(gp[:,:,0],gp[:,:,1],m.layer[:,None]);result=m.solve(op,np.zeros(m.nd,complex),p)
    # Same physical material-interior points in every grid/domain. These are
    # raw derivatives at the requested point; no recovered/smoothed stresses.
    xs=np.linspace(-.3,3.6,31);zs=[];layers=[]
    for layer,(a,b) in enumerate(zip(np.r_[BOUNDS,2.][:-1],np.r_[BOUNDS,2.][1:])):
        zz=a+np.array([.17,.43,.79])*(b-a);zs.extend(zz);layers.extend([layer]*len(zz))
    xx,zz=np.meshgrid(xs,zs);points=np.c_[xx.ravel(),zz.ravel()];query_layers=np.repeat(layers,len(xs))
    fields=m.fields(result,points,C,permanent)
    # Zero mode admits an exact rigid translation. Fix that datum at native x=0,z=0;
    # no measured outcomes or fitted alignment parameters are involved.
    reference=m.fields(result,np.array([[0.,0.]]),C,permanent)[0,:3]
    raw_fields=fields.copy()
    if mode==0:fields[:,:3]-=reference
    x=np.linspace(0,3.3,331);raw_surface=m.surface(result['u'],x)*1000
    surface=raw_surface-raw_surface[0]-(raw_surface[-1]-raw_surface[0])*(x-x[0])/(x[-1]-x[0])
    np.savez_compressed(OUT/f'{tag}.npz',points=points,layers=query_layers,fields=fields,raw_fields=raw_fields,reference_displacement_m=reference,x=x,surface_mm=surface,raw_surface_mm=raw_surface)
    record=dict(case=tag,DOF=m.nd,elements=len(m.e),synthetic_eigenstrain_only=True,checks=result['checks'])
    (OUT/f'{tag}.json').write_text(json.dumps(record,indent=2));print(json.dumps(record),flush=True)

def comparison(a,b,kind):
    A=np.load(OUT/f'{a}.npz');B=np.load(OUT/f'{b}.npz');rows=[]
    masks={'all':np.ones(len(B['points']),bool)}
    for layer in range(7):masks[f'layer_{7-layer}']=B['layers']==layer
    for region,mask in masks.items():
        for quantity,sl in [('displacement',slice(0,3)),('strain',slice(3,9)),('stress',slice(9,15))]:
            aa=A['fields'][mask,sl];bb=B['fields'][mask,sl]
            value=float(np.linalg.norm(aa-bb)/max(np.linalg.norm(bb),1e-20))
            rows.append(dict(comparison=kind,coarser=a,finer=b,region=region,quantity=quantity,relative_L2=value,passed=value<=.02))
    delta=float(np.max(abs(A['surface_mm']-B['surface_mm'])));rel=float(np.linalg.norm(A['surface_mm']-B['surface_mm'])/np.linalg.norm(B['surface_mm']))
    rows.append(dict(comparison=kind,coarser=a,finer=b,region='surface',quantity='surface',relative_L2=rel,max_absolute_delta_mm=delta,passed=rel<=.02 and delta<=.05))
    return rows

def main():
    assert json.loads((HERE/'transverse_symmetric_equivalence_001/VERIFICATION.json').read_text())['passed']
    OUT.mkdir(exist_ok=False);assert patch_test()['passed']
    plan=[(0,96,64),(1,96,64),(2,96,64),(2,192,128),(2,384,256)]
    protocol=dict(datum_protocol='Mode0 displacement uses fixed native reference x0,z0, exact rigid translation; mode1 raw displacement; all strain and stress raw. Surface applies endpoint normalization at fixed numerical support0..3.3m. No outcome-driven alignment. Raw fields and surfaces retained.',far_field_grid='Beyond2m depth, growth1.2 for all levels; shallow grid unchanged; full spatial qualification required',scope='native-datum modal Q9 unloaded eigenstrain operator; synthetic numerical qualification only; absolute fixed-bottom datum not qualified',modes=[0,1],longitudinal_period_m=152.4,cases=plan,gates=dict(field_relative_L2=.02,surface_absolute_delta_mm=.05,free_equilibrium_energy_modal_balance=1e-8),resource=dict(RSS_GiB=3.,swap_growth_MiB=128.,wall_seconds_per_case=180),on_failed_mode='complete prescribed mode diagnostic cases then stop before remaining modes, profile inversion or teachers',material='2018 conditional fixed lab stiffness, seven recorded layers; no inferred FWD unique moduli',source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),HERE/'transverse_fourier_condensed_symmetric.py']},measured_profile_elevations_used=False)
    (OUT/'PROTOCOL_BEFORE_RUN.json').write_text(json.dumps(protocol,indent=2));processes=[];rows=[];completed=[]
    for mode in [0,1]:
        records=[]
        for level,width,depth in plan:
            tag=f'M{mode}_L{level}_W{width}_D{depth}'
            with (OUT/f'{tag}.log').open('w') as log:
                p=subprocess.Popen([sys.executable,__file__,'--child',str(level),str(width),str(depth),str(mode)],stdout=log,stderr=subprocess.STDOUT)
                start=time.monotonic();peak=0;stop=None
                initial_swap=float(re.search(r'used = ([0-9.]+)M',subprocess.check_output(['sysctl','vm.swapusage'],text=True)).group(1))
                while p.poll() is None:
                    rss=subprocess.run(['ps','-o','rss=','-p',str(p.pid)],capture_output=True,text=True).stdout.strip()
                    if rss:peak=max(peak,int(rss)*1024)
                    swap=float(re.search(r'used = ([0-9.]+)M',subprocess.check_output(['sysctl','vm.swapusage'],text=True)).group(1))
                    if peak>3*1024**3:stop='RSS cap'
                    if swap-initial_swap>128:stop='swap-growth cap'
                    if time.monotonic()-start>180:stop='wall cap'
                    if stop:
                        p.terminate()
                        try:p.wait(timeout=5)
                        except subprocess.TimeoutExpired:p.kill();p.wait()
                        break
                    time.sleep(.3)
            processes.append(dict(case=tag,pid=p.pid,exit_code=p.returncode,peak_sampled_RSS_bytes=peak,stop_reason=stop))
            (OUT/'PROCESS_LEDGER.json').write_text(json.dumps(processes,indent=2))
            if p.returncode!=0:
                (OUT/'DECISION.json').write_text(json.dumps(dict(passed=False,reason=stop or 'child failure',field_profile_fit_allowed=False),indent=2));return
            records.append(json.loads((OUT/f'{tag}.json').read_text()));print(json.dumps(records[-1]),flush=True)
        mode_rows=[]
        for a,b,kind in [('L0_W96_D64','L1_W96_D64','mesh_0_1_diagnostic'),('L1_W96_D64','L2_W96_D64','mesh_1_2_required'),('L2_W96_D64','L2_W192_D128','domain_small_diagnostic'),('L2_W192_D128','L2_W384_D256','domain_large_required')]:mode_rows.extend(comparison(f'M{mode}_{a}',f'M{mode}_{b}',kind))
        rows.extend(mode_rows);pd.DataFrame(rows).to_csv(OUT/'CONVERGENCE.csv',index=False)
        algebraic=all(max(r['checks'].values())<=1e-8 for r in records)
        passed=all(r['passed'] for r in mode_rows if r['comparison'].endswith('_required')) and algebraic
        completed.append(dict(mode=mode,passed=bool(passed),algebraic_pass=algebraic))
        if not passed:break
    decision=dict(passed=len(completed)==2 and all(r['passed'] for r in completed),modes=completed,failed_required_rows=[r for r in rows if r['comparison'].endswith('_required') and not r['passed']],profile_fit_calls=0,field_validation=False,reason='Static operator only; dynamic material, traffic and observation conditions remain')
    (OUT/'DECISION.json').write_text(json.dumps(decision,indent=2));print(json.dumps(decision),flush=True)

if __name__=='__main__':
    if '--child' in sys.argv:child(*map(int,sys.argv[2:6]))
    else:main()
