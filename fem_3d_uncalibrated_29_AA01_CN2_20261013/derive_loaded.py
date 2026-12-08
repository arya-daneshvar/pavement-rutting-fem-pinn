"""Additional mechanics-only fields, derived before evaluation from sealed states."""
import os,sys,json,time,hashlib
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
HERE=Path(__file__).resolve().parent
accesses=[]
def guard(event,args):
    if event!='open':return
    path,mode,flags=args
    if not isinstance(path,(str,bytes,os.PathLike)):return
    p=Path(os.fsdecode(path)).resolve();is_read=('r' in mode or '+' in mode) if isinstance(mode,str) else not(flags & (os.O_WRONLY|os.O_RDWR))
    if is_read and p.suffix in {'.json','.csv','.parquet','.npz'}:
        if p.is_relative_to(HERE.parent) and not p.is_relative_to(HERE):raise PermissionError('Mechanics derivation cannot read external outcome or calibrated files')
        if p.is_relative_to(HERE):accesses.append(str(p.relative_to(HERE)))
sys.addaudithook(guard)
from permanent import *
raw_parquet=pd.read_parquet
def tracked_parquet(path,*args,**kwargs):
    pp=Path(path).resolve()
    if not pp.is_relative_to(HERE):raise PermissionError('External parquet forbidden in mechanics derivation')
    accesses.append(str(pp.relative_to(HERE)));return raw_parquet(path,*args,**kwargs)
pd.read_parquet=tracked_parquet
seal=json.loads((P/'PREDICTIONS_SEALED_BEFORE_EVALUATION.json').read_text())
assert hashlib.sha256((P/'PROTOCOL.json').read_bytes()).hexdigest()==seal['protocol_sha256']
for name,h in seal['state_sha256'].items():assert hashlib.sha256((P/name).read_bytes()).hexdigest()==h
assert Q['constitutive']['reference_eta_Pa_weighted_ESAL']==1e11
body=Body(1,surface_data());ctx=History(body);checks=[]
for date in Q['dates'][1:]:
    state=np.load(P/f'PRIMARY_STATE_{date}.npz');assert np.allclose(body.nodes,state['nodes_m'],rtol=0,atol=1e-12);assert np.array_equal(body.e,state['elements']);p=state['permanent_strain'];u0=state['displacement_unloaded_m'].ravel();u=np.zeros(body.nd);u[body.free]=ctx.lu0.solve((body.force+body.rhs(stress_apply(ctx.C0,p)))[body.free]);eps=body.strains(u);stress=stress_apply(ctx.C0,eps-p);internal=body.rhs(stress);r=internal-body.force;eq=float(np.linalg.norm(r[body.free])/np.linalg.norm(body.force[body.free]));reaction=float(abs(r[body.fixed[body.fixed%3==2]].sum()+body.force.sum())/body.force.sum());eps0=body.strains(u0);psi0=.5*dot(eps0-p,stress_apply(ctx.C0,eps0-p),body.w);psi=.5*dot(eps-p,stress_apply(ctx.C0,eps-p),body.w);work=.5*float(body.force@(u-u0));energy=abs(psi-psi0-work)/max(abs(work),1e-30);assert max(eq,reaction,energy)<1e-8
    np.savez_compressed(P/f'LOADED_AVERAGE_FIELDS_{date}.npz',displacement_loaded_m=u.reshape(-1,3),strain_loaded=eps,stress_loaded_Pa=stress,permanent_strain=p,internal_forces_N=internal.reshape(-1,3),applied_forces_N=body.force.reshape(-1,3));checks.append(dict(date=date,equilibrium_relative=eq,reaction_relative=reaction,elastic_reload_energy_relative=energy,pass_gate=True,load='80kN cycle-averaged passage; not instantaneous wheel stress'))
assert 'observations' not in sys.modules
save('LOADED_FIELDS_CHECKS.json',checks);save('LOADED_FIELDS_READ_AUDIT.json',dict(read_artifacts=sorted(set(accesses)),post2018_profile_reads=[],calibrated_parameter_reads=[]));seal['derived_loaded_field_sha256']={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in P.glob('LOADED_AVERAGE_FIELDS_*.npz')};seal['derived_loaded_fields_before_evaluation']=True;save('PREDICTIONS_SEALED_BEFORE_EVALUATION.json',seal);print('All three loaded-average/internal-force states derived and sealed before evaluation.')
