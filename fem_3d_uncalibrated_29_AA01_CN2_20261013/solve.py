"""Outcome-isolated mechanics stage. No evaluation module is imported here."""
import os,sys,json,time,hashlib,gc
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
HERE=Path(__file__).resolve().parent;WORKSPACE=HERE.parent
read_log=[];denied=[]
def guard_path(path,reader='open'):
    if not isinstance(path,(str,bytes,os.PathLike)):return
    p=Path(os.fsdecode(path)).resolve()
    if p.suffix.lower() not in {'.json','.csv','.parquet','.npz','.md','.txt'}:return
    if p.is_relative_to(WORKSPACE) and not p.is_relative_to(HERE):
        denied.append(dict(path=str(p),reader=reader));raise PermissionError('Outcome isolation: solver cannot read external study/data artifacts')
    if p.is_relative_to(HERE):
        if p.name.startswith(('STATION_METRICS','PROFILE_CURVES','SURFACE_PROFILES','PROFILE_AND_RUT','SCENARIO_COMPARISON','INCREMENT_METRICS','EVALUATION_')):raise PermissionError('Solver cannot read evaluation artifacts')
        read_log.append(dict(path=str(p.relative_to(HERE)),reader=reader))
def audit(event,args):
    if event=='open':
        mode=args[1];flags=args[2]
        is_read=('r' in mode or '+' in mode) if isinstance(mode,str) else not(flags & (os.O_WRONLY|os.O_RDWR))
        if is_read:guard_path(args[0])
sys.addaudithook(audit)
from permanent import *
from mesh_tools import extend,load,statefile
for method in ['read_csv','read_parquet']:
    raw=getattr(pd,method)
    def guarded(path,*args,raw=raw,method=method,**kwargs):guard_path(path,'pandas.'+method);return raw(path,*args,**kwargs)
    setattr(pd,method,guarded)
for probe in [WORKSPACE/'fem_3d_permanent_29_AA01_CN2_20261013'/'PARAMETERS_FROZEN_BEFORE_EVALUATION.json',WORKSPACE/'fem_validation_29_AA01_CN2_201804_202212'/'NATIVE_LASER_POINTS.parquet']:
    try:
        with open(probe,'rb'):pass
    except PermissionError:pass
    else:raise RuntimeError('Outcome-isolation guard failed')
assert 'observations' not in sys.modules and 'plots' not in sys.modules
assert Q['constitutive']['reference_eta_Pa_weighted_ESAL']==1e11
logeta=11.;cases=[('primary',1,8,4,.25,0,100000,'surveys'),('baseline',1,8,4,.25,0,100000,'final'),('wander_015',1,8,4,.25,.15,100000,'final'),('wander_030',1,8,4,.25,.30,100000,'final'),('contact_015',1,8,4,.15,0,100000,'final'),('contact_035',1,8,4,.35,0,100000,'final'),('coarse',0,8,4,.25,0,100000,'surveys'),('step_refined',1,8,4,.25,0,50000,'surveys'),('width_12',1,12,4,.25,0,100000,'final'),('depth_8',1,8,8,.25,0,100000,'final'),('domain_12x8',1,12,8,.25,0,100000,'final'),('domain_12x8_graded',1,12,8,.25,0,100000,'final'),('domain_16x12_graded',1,16,12,.25,0,100000,'final')]
start=time.monotonic();save('MECHANICS_PROTOCOL_FROZEN.json',dict(cases=cases,eta_reference_Pa_weighted_ESAL=1e11,coefficient_selection='explicit round uncalibrated assumption; no profile/rut objective',parameter_refit=False,all_post2018_elevations_evaluation_only=True,domain_outer_grade_growth=1.5,fixed_gate=.02,profile_scores_cannot_select_scenario=True,retrospective_material_tests_allowed=True))
verify_law();patch_checks();material(Q);exposures=forcing();source=surface_data();core=Body(1,source);records=[];ctx=None;cache={};previous_domain=None
xv,yv=np.meshgrid(np.linspace(-1.8,1.8,121),np.linspace(.3048,152.0952,121))
def graded(D):
    out=[];z=4.;h=core.z[-1]-core.z[-2]
    while z<D-1e-9:
        if D-z<=h or D-z-h<.5*h:out.append(D);break
        z+=h;out.append(z);h*=1.5
    return out
for name,level,W,D,half,wander,step,history in cases:
    print('Solving uncalibrated 3D case',name,flush=True);t=time.monotonic()
    if name in ['primary','baseline','wander_015','wander_030','contact_015','contact_035']:m=core;mask=np.ones(len(m.e),bool)
    else:
        cache.clear();ctx=None;gc.collect()
        if name in ['coarse','step_refined']:m=Body(level,source);mask=None
        else:m,mask=extend(core,source,W,D,graded(D) if 'graded' in name else None)
    load_info=load(m,half,wander)
    if ctx is None:
        ctx=History(m);raw_factor=m.factor;cache={};main_key=[None]
        def bounded_factor(C,raw=raw_factor,cache=cache,main_key=main_key):
            key=hashlib.sha256(C.tobytes()).hexdigest()
            if key not in cache:
                if main_key[0] is None:main_key[0]=key
                for oldkey in list(cache):
                    if oldkey!=main_key[0]:del cache[oldkey]
                cache[key]=raw(C)
            return cache[key]
        m.factor=bounded_factor
    xp=exposures if history=='surveys' else np.array([0.,exposures[-1]])
    snaps,checks,steps=ctx.simulate(logeta,xp,step);assert checks['pass'];final=snaps[-1];statefile(name,m,final);steps.to_csv(P/(name.upper()+'_HISTORY.csv'),index=False)
    if history=='surveys':
        for date,snap in zip(Q['dates'][1:],snaps):
            if name=='primary':statefile('PRIMARY_STATE_'+date,m,snap);(P/('PRIMARY_STATE_'+date+'_STATE.npz')).rename(P/f'PRIMARY_STATE_{date}.npz')
    row=dict(case=name,mesh=m.info,load=load_info,checks=checks,seconds=time.monotonic()-t,coefficient_source='uncalibrated assumption',history=history)
    surf=m.interpolate_surface(final['u'],xv.ravel(),yv.ravel())
    if name=='primary':
        primary_fields=[dict(surface=m.interpolate_surface(s['u'],xv.ravel(),yv.ravel()),p_norm=s['p_rms'],stress_norm=s['stress_rms_Pa']) for s in snaps];primary_final=dict(u=final['u'].copy(),p=final['p'].copy())
        for group,layers in [('asphalt',[3,4,5,6,7]),('granular_subbase',[2]),('subgrade',[1])]:
            pp=final['p'].copy();pp[~np.isin(np.array(Q['layer_numbers'])[m.layer],layers)]=0;u=np.zeros(m.nd);u[m.free]=ctx.lu0.solve(m.rhs(stress_apply(ctx.C0,pp))[m.free]);
            if group=='asphalt':contrib={}
            contrib[group]=u.reshape(-1,3)
        assert np.allclose(sum(contrib.values()),final['u'].reshape(-1,3),atol=1e-10);np.savez_compressed(P/'LAYER_DISPLACEMENT_CONTRIBUTIONS.npz',**contrib)
    if name=='baseline':
        reference=dict(surface=surf.copy(),p=final['p'].copy(),stress=final['stress'].copy());weights=m.w.copy();part=dict(displacement_relative=float(np.linalg.norm(final['u']-primary_final['u'])/np.linalg.norm(primary_final['u'])),permanent_strain_relative=float(np.linalg.norm(final['p']-primary_final['p'])/np.linalg.norm(primary_final['p'])));part['pass_gate']=max(part.values())<=.02;save('SURVEY_PARTITION_CHECK.json',part)
        for factor in [.8,1.2]:
            scaled={k:v*factor for k,v in final.items() if k in ['u','p','stress']};statefile(f'force_{int(80*factor)}kN',m,scaled)
    if name in ['coarse','step_refined']:
        conv=[]
        for date,pf,snap in zip(Q['dates'][1:],primary_fields,snaps):
            sf=m.interpolate_surface(snap['u'],xv.ravel(),yv.ravel());vals=dict(surface_relative=float(np.linalg.norm(sf-pf['surface'])/np.linalg.norm(pf['surface'])),stress_norm_relative=float(abs(snap['stress_rms_Pa']-pf['stress_norm'])/pf['stress_norm']),p_norm_relative=float(abs(snap['p_rms']-pf['p_norm'])/pf['p_norm']));conv.append(dict(date=date,**vals,pass_gate=max(vals.values())<=.02))
        row['convergence']=conv
    if name.startswith(('width','depth','domain')):
        assert np.allclose(m.w[mask],weights,atol=1e-12,rtol=0);common=dict(surface=surf.copy(),p=final['p'][mask],stress=final['stress'][mask]);vals={}
        for key,v in common.items():
            if key=='surface':vals[key]=float(np.linalg.norm(v-reference[key])/np.linalg.norm(reference[key]))
            else:vals[key]=float(np.sqrt(np.sum(weights[:,:,None]*(v-reference[key])**2)/np.sum(weights[:,:,None]*reference[key]**2)))
        row['relative_to_baseline']=vals;row['domain_gate_pass']=max(vals.values())<=.02
        if name=='domain_12x8':uniform={k:v.copy() for k,v in common.items()}
        if name=='domain_12x8_graded':
            previous_domain={k:v.copy() for k,v in common.items()};vals={k:float(np.linalg.norm(v-uniform[k])/np.linalg.norm(uniform[k])) if k=='surface' else float(np.sqrt(np.sum(weights[:,:,None]*(v-uniform[k])**2)/np.sum(weights[:,:,None]*uniform[k]**2))) for k,v in common.items()};save('OUTER_MESH_COARSENING_CHECK.json',dict(**vals,pass_gate=max(vals.values())<=.02))
        if name=='domain_16x12_graded':
            vals={k:float(np.linalg.norm(v-previous_domain[k])/np.linalg.norm(previous_domain[k])) if k=='surface' else float(np.sqrt(np.sum(weights[:,:,None]*(v-previous_domain[k])**2)/np.sum(weights[:,:,None]*previous_domain[k]**2))) for k,v in common.items()};row['relative_to_12x8']=vals;row['successive_domain_gate_pass']=max(vals.values())<=.02
    records.append(row);save('MECHANICS_RESULTS.json',records);print(name,'accepted',round(row['seconds'],1),'seconds',flush=True)
    if name not in ['primary','baseline','wander_015','wander_030','contact_015']:cache.clear();ctx=None
    del snaps,final;gc.collect()
assert 'observations' not in sys.modules and 'plots' not in sys.modules
actual_reads=sorted({r['path'] for r in read_log});save('SOLVER_READ_AUDIT.json',dict(read_artifacts=actual_reads,post2018_profile_reads=[],calibrated_parameter_reads=[],blocked_test_probes=denied,no_evaluation_module_imported=True))
files={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in P.glob('*.npz')};save('PREDICTIONS_SEALED_BEFORE_EVALUATION.json',dict(state_sha256=files,protocol_sha256=hashlib.sha256((P/'PROTOCOL.json').read_bytes()).hexdigest(),mechanics_protocol_sha256=hashlib.sha256((P/'MECHANICS_PROTOCOL_FROZEN.json').read_bytes()).hexdigest(),eta_reference=1e11,no_rutting_outcome_calibration=True,no_post2018_profile_read_by_solver=True,known_historical_outcomes_not_newly_blind=True))
save('MECHANICS_RUN_TIME.json',dict(seconds=time.monotonic()-start,completed_histories=len(records)));print('All mechanics predictions sealed. Evaluation has not run.',flush=True)
