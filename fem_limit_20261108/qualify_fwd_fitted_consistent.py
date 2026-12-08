"""Test the declared FWD stiffness envelope before conventional inversion."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import sys,json,time,subprocess,hashlib,re
import numpy as np
import pandas as pd
from quadratic_axisym_graded import Model
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'inverse_pinn_stiffness_29AA01_20261017'))
from fem import sample_points
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OUT=HERE/'fwd_fitted_spatial_002'
OLD=ROOT/'inverse_pinn_stiffness_29AA01_20261017'

def child(level,extent,base,sub):
    tag=f'B{base}_S{sub}_L{level}_D{extent}'
    E=np.asarray(json.loads((OLD/'MATERIALS.json').read_text())['2018-04-24']);E[-2:]=[base,sub]
    start=time.monotonic();m=Model(level,extent);s=m.solve(E)
    pts,w,layers=sample_points();u,e,t=m.fields(s,pts);r=np.array([0,.075,.15,.203,.305,.457,.610,.914,1.219,1.524])
    np.savez_compressed(OUT/f'{tag}.npz',points=pts,weights=w,layers=layers,displacement=u,strain=e,stress=t,surface_um=m.surface(s,r),radii=r)
    record=dict(case=tag,seconds=time.monotonic()-start,E_MPa=E.tolist(),DOF=m.nd,**s['checks'])
    (OUT/f'{tag}.json').write_text(json.dumps(record,indent=2));print(json.dumps(record),flush=True)

def compare(a,b,kind):
    A=np.load(OUT/f'{a}.npz');B=np.load(OUT/f'{b}.npz');pts=B['points'];w=B['weights']
    rows=[dict(comparison=kind,coarser=a,finer=b,region='surface_sensors_contact',quantity='surface',relative_L2=float(np.linalg.norm(A['surface_um']-B['surface_um'])/np.linalg.norm(B['surface_um'])))]
    regions={'all':np.ones(len(w),bool),'contact':(pts[:,0]<.3)&(pts[:,1]<.5)}
    for i in range(7):regions[f'layer_{7-i}']=B['layers']==i
    from fem import BOUNDS
    for z in BOUNDS[1:]:regions[f'interface_{z:.5f}']=(abs(pts[:,1]-z)<.025)&(pts[:,0]<.6)
    for region,mask in regions.items():
        for q in ['displacement','strain','stress']:
            value=np.sqrt(np.sum(w[mask,None]*(A[q][mask]-B[q][mask])**2)/np.sum(w[mask,None]*B[q][mask]**2))
            rows.append(dict(comparison=kind,coarser=a,finer=b,region=region,quantity=q,relative_L2=float(value)))
    return rows

def main():
    OUT.mkdir(exist_ok=False)
    bounds=[(100.0,191.37213661014877)]
    protocol=dict(max_child_RSS_GiB=3.,max_swap_growth_MiB=128.,resource_justification='Graded subgrade spacing grows by 1+.06/2**level below 0.381m until2m, then inherited far-field growth. Local contact grids and numerical tolerances unchanged. All corner cases must requalify.',corners=bounds,per_corner=[(1,256),(2,128),(2,256)],gates=dict(relative_L2=.02,algebraic=1e-8),on_first_failed_corner='complete corner comparisons and stop before inversion',source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),HERE/'quadratic_axisym_graded.py',HERE/'compensated_residual.py',HERE/'element_action.py',HERE/'FWD_PROTOCOL_BEFORE_RUN.json']})
    (OUT/'PROTOCOL_BEFORE_RUN.json').write_text(json.dumps(protocol,indent=2))
    processes=[];gates=[];complete=[]
    for base,sub in bounds:
        for level,extent in protocol['per_corner']:
            tag=f'B{base}_S{sub}_L{level}_D{extent}'
            with (OUT/f'{tag}.log').open('w') as log:
                p=subprocess.Popen([sys.executable,__file__,'--child',str(level),str(extent),str(base),str(sub)],stdout=log,stderr=subprocess.STDOUT)
                start=time.monotonic();peak=0;stop=None
                initial_swap=float(re.search(r'used = ([0-9.]+)M',subprocess.check_output(['sysctl','vm.swapusage'],text=True)).group(1))
                while p.poll() is None:
                    rss=subprocess.run(['ps','-o','rss=','-p',str(p.pid)],capture_output=True,text=True).stdout.strip()
                    if rss:peak=max(peak,int(rss)*1024)
                    if peak>3*1024**3:stop='RSS resource limit'
                    swap=float(re.search(r'used = ([0-9.]+)M',subprocess.check_output(['sysctl','vm.swapusage'],text=True)).group(1))
                    if swap-initial_swap>128.:stop='swap growth resource limit'
                    if time.monotonic()-start>180:stop='wall-time resource limit'
                    if stop:
                        p.terminate()
                        try:p.wait(timeout=5)
                        except subprocess.TimeoutExpired:p.kill();p.wait()
                        break
                    time.sleep(.2)
            processes.append(dict(case=tag,pid=p.pid,exit_code=p.returncode,peak_sampled_RSS_bytes=peak,stop_reason=stop))
            (OUT/'PROCESS_LEDGER.json').write_text(json.dumps(processes,indent=2))
            if p.returncode!=0:
                (OUT/'DECISION.json').write_text(json.dumps(dict(passed=False,reason=stop or 'child failure',field_fit_allowed=False),indent=2));return
            print((OUT/f'{tag}.json').read_text(),flush=True)
        stem=f'B{base}_S{sub}'
        rows=compare(f'{stem}_L1_D256',f'{stem}_L2_D256','mesh')+compare(f'{stem}_L2_D128',f'{stem}_L2_D256','domain')
        for row in rows:row['pass_2pct']=row['relative_L2']<=.02
        gates.extend(rows);pd.DataFrame(gates).to_csv(OUT/'CONVERGENCE.csv',index=False)
        records=[json.loads((OUT/f'{stem}_L{l}_D{d}.json').read_text()) for l,d in protocol['per_corner']]
        algebraic=all(all(r[k]<1e-8 for k in ['free_equilibrium','vertical_reaction','energy','external_work','load_relative']) for r in records)
        complete.append(dict(granular_MPa=base,subgrade_MPa=sub,algebraic_pass=algebraic,spatial_pass=all(r['pass_2pct'] for r in rows)))
        if not (algebraic and all(r['pass_2pct'] for r in rows)):break
    decision=dict(passed=len(complete)==1 and all(r['algebraic_pass'] and r['spatial_pass'] for r in complete),corners=complete,failed_rows=[r for r in gates if not r['pass_2pct']],field_fit_allowed=False,reason='Fine-mesh and domain check at conditional FWD-fitted stiffness only; permanent law remains unidentified')
    (OUT/'DECISION.json').write_text(json.dumps(decision,indent=2));print(json.dumps(decision),flush=True)

if __name__=='__main__':
    if '--child' in sys.argv:child(int(sys.argv[2]),int(sys.argv[3]),float(sys.argv[4]),float(sys.argv[5]))
    else:main()
