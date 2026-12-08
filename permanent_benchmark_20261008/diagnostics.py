"""Diagnostic replay; no calibration selection or field noise-floor inference."""
from pathlib import Path
import json,hashlib
import numpy as np,pandas as pd
from .material import load,predict
from .monitor import Storage
from ablation_study.wire_rut import wire_reference_depths
P=Path(__file__).parent;O=P/'outputs'
def run():
 with Storage('state_and_survey_supported_components'):
  f=json.loads((O/'calibration_frozen.json').read_text());d,g=load('01');theta=np.array(f['theta']);base,_=predict(d,theta,.255);alts=[]
  for eta0 in [0.,.001,.005]:
   tt=theta.copy();tt[3]*=np.exp(-eta0/tt[0]);pp,_=predict(d,tt,.255,eta0)
   alts.append(dict(initial_viscous_strain=eta0,sigma_reference_MPa=float(tt[3]),relative_observed_history_max_difference=float(np.max(np.abs(pp-base))),interpretation='joint reference stress and nonnegative origin viscous state gauge in this scalar law; origin relative observations cannot identify both'))
  logtheta=np.log(theta);step=1e-5;scale=f['calibration_scale_strain'];jac=np.column_stack([(predict(d,np.exp(logtheta+np.eye(4)[j]*step),.255)[0]-predict(d,np.exp(logtheta-np.eye(4)[j]*step),.255)[0])/(2*step*scale) for j in range(4)]);uu,sv,vh=np.linalg.svd(jac,full_matrices=False);sensitivity=[]
  for delta in [-.05,0.,.05]:
   trial=np.exp(logtheta+delta*vh[-1]);pp,_=predict(d,trial,.255);sensitivity.append(dict(log_parameter_weak_direction_shift=delta,theta=trial.tolist(),calibration_NRMSE=float(np.sqrt(np.mean((pp-d.true_strain)**2))/scale),statistical_interval=False))
  units=dict(gauge_mm=g,max_WAK_displacement_strain_difference=float(np.max(np.abs(d.engineering_WAK-d.displacement_strain_replay))),engineering_to_true_strain_used=True)
  r=pd.read_csv(P.parent/'mechanics_followup_20261007/outputs/transverse_registration.csv');m=json.loads((P.parent/'mechanics_followup_20261007/outputs/measurement_result.json').read_text())
  rng=np.random.default_rng(8103);cases=[];worst=0.
  for i in range(1000):
   x=np.linspace(0,3.6,13);z=rng.normal(0,5,13);noise=rng.uniform(-.5,.5,13);a=wire_reference_depths(x,z);b=wire_reference_depths(x,z+noise);err=max(abs(a[k]-b[k]) for k in a);worst=max(worst,err)
  x=np.array([0.,.9,1.8,2.7,3.6]);z=np.array([0.,-5.,0.,-4.,0.]);noise=np.array([.5,-.5,.5,-.5,.5]);a=wire_reference_depths(x,z);b=wire_reference_depths(x,z+noise);exact=max(abs(a[k]-b[k]) for k in a);assert abs(exact-1)<1e-12 and worst<=1+1e-12
  # Bound proof: least concave majorant is monotone and equivariant under constant
  # shifts, hence sup-norm nonexpansive. M(z)-z changes <=2*delta; max/mean
  # are nonexpansive. Affine normalization cancels from M(z)-z.
  survey=dict(source_visit_rows=m['source_visits'],same_date_distinct_repeat_rows=m['distinct_same_date_candidate_rows'],instrument_repeatability_variance=None,temporal_error_correlation=None,registration_profiles=len(r),registration_physically_certified=int(r.physical_location_certified.sum()),max_p95_transverse_offset_m=float(r.offset_nearest_p95_m.max()),conditional_input_rounding_mm=.5,conditional_full_visit_wire_absolute_error_bound_mm=1.,conditional_progression_error_bound_mm=2.,quantization_random_operator_cases=1000,quantization_max_case_error_mm=worst,quantization_attaining_case_error_mm=exact,conditions='fixed physical station and lateral grid; each input elevation rounded nearest1mm; no claim all archived devices obey this encoding; deterministic bound, not stochastic noise variance',full_visit_target_preserved=True,common_station_subset_only_diagnostic=True)
  (O/'identification_diagnostics.json').write_text(json.dumps(dict(origin_state_parameter_gauge=alts,units=units,local_parameter_sensitivity=sensitivity,jacobian_singular_values=sv.tolist(),uncertainty_scope='conditional numerical sensitivity set only; no statistically calibrated parameter CI because history rows are dependent and independent replicates insufficient'),indent=2));(O/'survey_components.json').write_text(json.dumps(survey,indent=2));print(json.dumps(dict(identification=alts,survey=survey),indent=2))
if __name__=='__main__':run()
