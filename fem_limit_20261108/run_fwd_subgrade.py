"""Conditional effective-stiffness inverse; gated, measured FWD, no rut labels."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import json,time,hashlib
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from quadratic_axisym_cached_graded import Model
HERE=Path(__file__).resolve().parent
OUT=HERE/'fwd_inverse_002_subgrade'

def main():
    gate=json.loads((HERE/'stiffness_envelope_008_graded/DECISION.json').read_text())
    assert gate['passed'],'Do not fit using a failed stiffness envelope'
    assert json.loads((HERE/'cache_graded_validation_001/VERIFICATION.json').read_text())['passed']
    previous=json.loads((HERE/'fwd_inverse_001/DECISION.json').read_text())
    assert not previous['identification_pass'] and previous['field_fits']==0
    OUT.mkdir(exist_ok=False)
    protocol=dict(scope='prespecified subgrade-only fallback after two-parameter identification failed; granular E fixed at nominal100MPa, conditional on 2018 lab AC, layer5 interpolation, fixed Poisson ratios and static10Hz approximation',date='2018-04-24',granular_fixed_MPa=100.,bounds_MPa=[[10,500]],starts_MPa=[[30],[80],[200]],synthetic_truths_MPa=[[80]],synthetic_noise='fixed seed1729, average of six sampled training repeat-residual vectors; no invented noise floor',gates=dict(jacobian_condition=100.,synthetic_relative_recovery=.05,empirical_perturbed_relative_recovery=.2),objective='unweighted nine-sensor deflection residual in um, all training stations equally weighted',max_fit_nfev=60,max_unique_FEM_evaluations=400,max_wall_seconds=900,spatial_holdout_rule='even/odd fixed stations from source, evaluated only after calibration coefficients written',temporal_FWD_or_rut_outcomes_loaded=False,field_claim='conditional recoverable fit only; not unique physical moduli or permanent strain',source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),HERE/'quadratic_axisym_cached_graded.py',HERE/'element_action.py']})
    (OUT/'PROTOCOL_BEFORE_FIT.json').write_text(json.dumps(protocol,indent=2))
    baseline=np.asarray(json.loads((HERE/'fwd_inputs_001/MATERIALS.json').read_text())['2018-04-24'])
    labels=pd.read_csv(HERE/'fwd_inputs_001/BASINS.csv')
    training=labels[labels.split.eq('calibration')]
    radii=training.groupby('sensor').radius_m.first().to_numpy()
    target=np.stack([g.sort_values('sensor').mean_um.to_numpy() for _,g in training.groupby('station_m')])
    noise=np.array([r['residual_um'] for r in json.loads((HERE/'fwd_inputs_001/TRAINING_REPEAT_RESIDUALS.json').read_text())])
    rng=np.random.default_rng(1729);start=time.monotonic();cache={};ledger=[]
    model=Model(1,256.)
    def curve(log_parameters):
        key=tuple(np.round(log_parameters,12))
        if key in cache:return cache[key]
        if len(cache)>=400 or time.monotonic()-start>900:raise RuntimeError('Declared FWD inverse compute bound reached')
        parameters=np.exp(log_parameters);E=baseline.copy();E[-2]=100.;E[-1]=parameters[0]
        t=time.monotonic();result=model.solve(E)
        checks=result['checks']
        if not all(checks[k]<1e-8 for k in ['free_equilibrium','vertical_reaction','energy','external_work','load_relative']):raise RuntimeError('Candidate failed force/energy gate')
        response=model.surface(result,radii);cache[key]=response
        ledger.append(dict(granular_MPa=100.,subgrade_MPa=float(parameters[0]),seconds=time.monotonic()-t,response_um=response.tolist(),checks=checks))
        (OUT/'SOLVE_LEDGER.json').write_text(json.dumps(ledger,indent=2));return response
    bounds=np.log([[10],[500]])
    def fit(observed,initial):
        solution=least_squares(lambda x:(curve(x)-observed).ravel(),np.log(initial),bounds=bounds,diff_step=1e-4,max_nfev=60,ftol=1e-10,gtol=1e-9,xtol=1e-9)
        return dict(parameters_MPa=np.exp(solution.x).tolist(),success=bool(solution.success),nfev=int(solution.nfev),cost=float(solution.cost),message=str(solution.message)),solution.x
    tests=[]
    for truth in protocol['synthetic_truths_MPa']:
        true=np.asarray(truth,float);response=curve(np.log(true));h=.001
        jac=np.column_stack([(curve(np.log(true)+h*np.eye(1)[k])-curve(np.log(true)-h*np.eye(1)[k]))/(2*h) for k in range(1)])
        condition=float(np.linalg.cond(jac))
        perturbed=response+noise[rng.integers(len(noise),size=len(target))].mean(axis=0)
        for kind,observed,limit in [('noise_free',response,.05),('empirical_repeat_perturbed',perturbed,.2)]:
            for initial in protocol['starts_MPa']:
                fitted,_=fit(observed,initial)
                error=float(np.max(abs(np.asarray(fitted['parameters_MPa'])/true-1)))
                tests.append(dict(truth_MPa=truth,kind=kind,initial_MPa=initial,jacobian_condition=condition,relative_parameter_error=error,passed=condition<=100 and error<=limit and fitted['success'],fit=fitted))
                (OUT/'IDENTIFICATION_TESTS.json').write_text(json.dumps(tests,indent=2))
        if not all(r['passed'] for r in tests):
            (OUT/'DECISION.json').write_text(json.dumps(dict(identification_pass=False,field_fits=0,reason='Synthetic/empirical-repeat identification gate failed',failed_tests=[r for r in tests if not r['passed']]),indent=2));return
    fits=[]
    for initial in protocol['starts_MPa']:
        fitted,x=fit(target,initial);fits.append(dict(initial_MPa=initial,**fitted))
    winner=min(fits,key=lambda x:x['cost'])
    (OUT/'CALIBRATED_BEFORE_SPATIAL_EVALUATION.json').write_text(json.dumps(dict(selected=winner,all_starts=fits),indent=2))
    prediction=curve(np.log(winner['parameters_MPa']));control=curve(np.log([80]))
    evaluated=labels.copy()
    evaluated['fitted_um']=prediction[evaluated.sensor.to_numpy()-1]
    evaluated['baseline_um']=control[evaluated.sensor.to_numpy()-1]
    evaluated.to_csv(OUT/'PREDICTIONS.csv',index=False)
    metrics=[]
    for split,g in evaluated.groupby('split'):
        for name in ['fitted','baseline']:
            error=g[f'{name}_um']-g.mean_um
            metrics.append(dict(split=split,model=name,RMSE_um=float(np.sqrt(np.mean(error**2))),MAE_um=float(np.mean(abs(error))),max_absolute_error_um=float(abs(error).max()),stations=int(g.station_m.nunique())))
    pd.DataFrame(metrics).to_csv(OUT/'METRICS.csv',index=False)
    decision=dict(identification_pass=True,field_fits=3,granular_fixed_MPa=100.,subgrade_fitted_MPa=winner['parameters_MPa'][0],conditional_recoverable_fit_only=True,independent_temporal_validation=False,permanent_law_identified=False,profile_fit_calls=0,unique_FEM_solves=len(cache),seconds=time.monotonic()-start,goal_complete=False,next='Fine-mesh check at fitted parameters and model discrepancy assessment before use in profile FEM')
    (OUT/'DECISION.json').write_text(json.dumps(decision,indent=2));print(json.dumps(decision,indent=2))

if __name__=='__main__':main()
