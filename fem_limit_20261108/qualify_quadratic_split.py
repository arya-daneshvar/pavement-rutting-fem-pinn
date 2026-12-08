"""Larger/finer recoverable FEM preflight; no profile or FWD outcome fitting."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import sys,json,time,hashlib,subprocess,gc
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
OLD=ROOT/'inverse_pinn_stiffness_29AA01_20261017'
sys.path.insert(0,str(OLD))
from fem import sample_points
from quadratic_axisym_split import Model,patch_test
OUT=HERE/'recoverable_quadratic_004_split'

def child(level,extent):
    E=np.asarray(json.loads((OLD/'MATERIALS.json').read_text())['2018-04-24'])
    start=time.monotonic()
    m=Model(level,extent)
    s=m.solve(E)
    points,w,layers=sample_points()
    disp,strain,stress=m.fields(s,points)
    radii=np.array([0,.075,.15,.203,.305,.457,.610,.914,1.219,1.524])
    tag=f'L{level}_D{extent:g}'
    np.savez_compressed(OUT/f'{tag}.npz',points=points,weights=w,layers=layers,displacement=disp,strain=strain,stress=stress,surface_um=m.surface(s,radii),radii=radii)
    np.savez_compressed(OUT/f'{tag}_NODAL_STATE.npz',u_high=s['u'],u_low=s['u_low'],r=m.r,z=m.z,E_MPa=E)
    record=dict(case=tag,level=level,extent_m=extent,DOF=m.nd,elements=len(m.e),seconds=time.monotonic()-start,**s['checks'])
    (OUT/f'{tag}.json').write_text(json.dumps(record,indent=2))
    print(json.dumps(record),flush=True)

def comparison(a,b,kind):
    A=np.load(OUT/f'{a}.npz');B=np.load(OUT/f'{b}.npz')
    assert np.array_equal(A['points'],B['points'])
    w=B['weights'];layers=B['layers'];pts=B['points']
    rows=[dict(comparison=kind,coarser=a,finer=b,region='sensors_and_contact',quantity='surface',relative_L2=float(np.linalg.norm(A['surface_um']-B['surface_um'])/np.linalg.norm(B['surface_um'])))]
    regions={'all_common_nearfield':np.ones(len(w),bool),'contact_nearfield':(pts[:,0]<.3)&(pts[:,1]<.5)}
    for layer in range(7):regions[f'layer_{7-layer}']=layers==layer
    from fem import BOUNDS
    for depth in BOUNDS[1:]:regions[f'interface_{depth:.5f}']=(abs(pts[:,1]-depth)<.025)&(pts[:,0]<.6)
    for name,mask in regions.items():
        for q in ['displacement','strain','stress']:
            norm=lambda v:np.sqrt(np.sum(w[mask,None]*v[mask]**2))
            rows.append(dict(comparison=kind,coarser=a,finer=b,region=name,quantity=q,relative_L2=float(norm(A[q]-B[q])/norm(B[q]))))
    return rows

def main():
    OUT.mkdir(exist_ok=False)
    plan=[(0,128),(1,128),(2,128),(2,256)]
    protocol=dict(scope='numerical recoverable 7-layer axisymmetric prerequisite; not permanent rutting or field inversion',plan=plan,max_case_wall_seconds=180,max_child_RSS_bytes=2*1024**3,gates=dict(all_common_and_each_layer_displacement_strain_stress_relative_L2=.02,surface_relative_L2=.02,equilibrium_energy_reaction_load=1e-8),reference_material='historical 2018 lab-interpolated E; geometry and assumed nu/100MPa granular/80MPa subgrade unchanged',prior_failures_unchanged=True,profile_scope='user authorizes early-profile calibration and later-survey evaluation; no such fitting in this preflight',source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),HERE/'quadratic_axisym_split.py',HERE/'compensated_residual.py',OLD/'fem.py',OLD/'MATERIALS.json']})
    (OUT/'PROTOCOL_BEFORE_RUN.json').write_text(json.dumps(protocol,indent=2))
    assert patch_test()['pass_gate']
    runs=[]
    for level,extent in plan:
        tag=f'L{level}_D{extent}'
        with (OUT/f'{tag}.log').open('w') as log:
            proc=subprocess.Popen([sys.executable,__file__,'--child',str(level),str(extent)],stdout=log,stderr=subprocess.STDOUT)
            started=time.monotonic();peak=0;stop=None
            while proc.poll() is None:
                rss=subprocess.run(['ps','-o','rss=','-p',str(proc.pid)],capture_output=True,text=True).stdout.strip()
                if rss:peak=max(peak,int(rss)*1024)
                if peak>protocol['max_child_RSS_bytes']:stop='RSS resource limit'
                if time.monotonic()-started>protocol['max_case_wall_seconds']:stop='wall-time resource limit'
                if stop:
                    proc.terminate()
                    try:proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:proc.kill();proc.wait()
                    break
                time.sleep(.2)
        runs.append(dict(case=tag,pid=proc.pid,exit_code=proc.returncode,peak_sampled_RSS_bytes=peak,stop_reason=stop))
        (OUT/'PROCESS_LEDGER.json').write_text(json.dumps(runs,indent=2))
        if proc.returncode!=0:
            (OUT/'DECISION.json').write_text(json.dumps(dict(passed=False,reason=stop or 'child failure',field_inversion_allowed=False),indent=2));return
        print((OUT/f'{tag}.json').read_text(),flush=True)
    rows=[]
    for a,b,kind in [('L0_D128','L1_D128','mesh_0_1_diagnostic'),('L1_D128','L2_D128','mesh_1_2_required'),('L2_D128','L2_D256','domain_128_256_required')]:
        rows.extend(comparison(a,b,kind))
    frame=pd.DataFrame(rows);frame['pass_2pct']=frame.relative_L2.le(.02)
    frame.to_csv(OUT/'CONVERGENCE.csv',index=False)
    required=frame[frame.comparison.str.endswith('_required')]
    records=[json.loads((OUT/f"{r['case']}.json").read_text()) for r in runs]
    algebraic=all(max(r[k] for k in ['free_equilibrium','vertical_reaction','energy','external_work','load_relative'])<1e-8 for r in records)
    decision=dict(passed=bool(required.pass_2pct.all() and algebraic),algebraic_pass=algebraic,failed_required_rows=required[~required.pass_2pct].to_dict('records'),field_inversion_allowed=False,permanent_model_qualified=False,reason='Independent homogeneous and material checks still required even if this convergence screen passes')
    (OUT/'DECISION.json').write_text(json.dumps(decision,indent=2));print(json.dumps(decision),flush=True)

if __name__=='__main__':
    if '--child' in sys.argv:child(int(sys.argv[2]),float(sys.argv[3]))
    else:main()
