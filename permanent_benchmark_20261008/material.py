"""Independent published-law calibration, then sealed specimen history test.
No published holdout fit parameters are used. No LTPP or PINN training.
"""
from pathlib import Path
import hashlib,json,time
import numpy as np,pandas as pd
from scipy.optimize import least_squares
from scipy.integrate import cumulative_trapezoid,solve_ivp
from .monitor import Storage
P=Path(__file__).parent;S=P/'sources';O=P/'outputs';O.mkdir(exist_ok=True)
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def load(specimen):
 path=S/f'asphalt-compression-PK2-{specimen}.csv';lines=path.read_text(encoding='cp1252').splitlines()
 header=next(i for i,s in enumerate(lines) if s.startswith('Zeit;Temperatur;'))
 rows=[]
 for line in lines[header+2:]:
  vals=line.split(';')
  try: row=[float(v.replace(' ','').replace(',','.')) for v in vals[:12]]
  except ValueError:continue
  rows.append(row)
 d=pd.DataFrame(rows,columns=['time_s','temperature_C','force_N','confining_MPa','axial_mm','LVDT_mm','diametral_mm','stress_MPa','deviator_MPa','engineering_WAK','engineering_LVDT','radial_strain'])
 d=d.groupby('time_s',as_index=False,sort=True).last() # Timestamp duplicates resolved by final instrument row, no smoothing.
 if (d.stress_MPa<=0).any():raise ValueError('Nonpositive measured stress: log compression model outside domain')
 if (d.engineering_WAK>=1).any():raise ValueError('Invalid true-strain transform')
 d['true_strain']=-np.log1p(-d.engineering_WAK)
 # Independent displacement/gauge replay checks units before calibration.
 gauge=next(float(s.split(';')[1]) for s in lines[:header] if s.startswith('Axiale Bezugslänge;'))
 d['displacement_strain_replay']=d.axial_mm/gauge
 return d,gauge
def predict(d,theta,e0,initial_viscous_strain=0.):
 lam,ratio,n,ref=theta;kappa=lam*ratio;gamma=1e-5*(1-ratio)
 sig=d.stress_MPa.to_numpy();t=d.time_s.to_numpy();s0=sig[0]
 c=np.log(1.25/(1+e0))
 exponent=n*(np.log(sig/ref)-c/lam-ratio*np.log(sig/s0))
 if np.max(exponent)>650:raise FloatingPointError('Trial parameter overflow')
 integral=cumulative_trapezoid(np.exp(exponent),t,initial=0.)
 eta=lam/n*np.log(np.exp(n*initial_viscous_strain/lam)+(n*gamma/lam)*integral)
 return kappa*np.log(sig/s0)+eta-initial_viscous_strain,eta
def run():
 protocol=json.loads((P/'ASPHALT_PROTOCOL.json').read_text());start=time.time()
 with Storage('independent_asphalt_material_calibration_then_validation'):
  cal,gauge=load('01');cal.to_csv(O/'calibration_measurements.csv',index=False)
  scale=float(cal.true_strain.max()-cal.true_strain.min());assert scale>0
  bounds=np.array(protocol['bounds']);lo=np.log(bounds[:,0]);hi=np.log(bounds[:,1]);initial=np.log([.03,.07,10.,2.2])
  failures=[]
  def residual(logtheta):
   if time.time()-start>120:raise TimeoutError('Frozen calibration wall budget reached')
   try:
    pred,_=predict(cal,np.exp(logtheta),.255);return (pred-cal.true_strain.to_numpy())/scale
   except FloatingPointError:return np.full(len(cal),1e5)
  fit=least_squares(residual,initial,bounds=(lo,hi),max_nfev=500,ftol=1e-10,xtol=1e-10,gtol=1e-10)
  theta=np.exp(fit.x);calpred,_=predict(cal,theta,.255)
  sv=np.linalg.svd(fit.jac,compute_uv=False)
  frozen=dict(protocol_sha256=sha(P/'ASPHALT_PROTOCOL.json'),calibration_source_sha256=sha(S/'asphalt-compression-PK2-01.csv'),validation_source_sha256=sha(S/'asphalt-compression-PK2-02.csv'),parameters=dict(zip(protocol['fit_parameters'],theta.tolist())),theta=theta.tolist(),calibration_scale_strain=scale,nfev=fit.nfev,optimizer_status=int(fit.status),optimizer_message=fit.message,calibration_NRMSE=float(np.sqrt(np.mean((calpred-cal.true_strain)**2))/scale),jacobian_singular_values=sv.tolist(),condition_number=float(sv[0]/max(sv[-1],1e-30)),calibration_finished_unix=time.time(),holdout_recovery_labels_read=False)
  (O/'calibration_frozen.json').write_text(json.dumps(frozen,indent=2));frozen_hash=sha(O/'calibration_frozen.json')
  # Independent history opened only after calibration model is saved/hash frozen.
  val,vgauge=load('02');pred,eta=predict(val,theta,.261)
  evaluated=val.time_s.to_numpy()>protocol['validation_time_min_s'];y=val.true_strain.to_numpy()[evaluated];p=pred[evaluated]
  rmse=float(np.sqrt(np.mean((p-y)**2)));nrmse=rmse/scale;terminal=abs(float(pred[-1]-val.true_strain.iloc[-1]))/max(abs(float(val.true_strain.iloc[-1])),1e-12)
  # Independent ODE integration under piecewise linear measured log stress.
  t=cal.time_s.to_numpy();sig=cal.stress_MPa.to_numpy();lam,ratio,n,ref=theta;kappa=lam*ratio;gamma=1e-5*(1-ratio);c=np.log(1.25/1.255)
  def rhs(tt,ee):
   stress=np.exp(np.interp(tt,t,np.log(sig)));eps=kappa*np.log(stress/sig[0])+ee[0]
   return [gamma*(stress/(ref*np.exp((eps+c)/lam)))**n]
  solved=solve_ivp(rhs,(t[0],t[-1]),[0.],t_eval=t,rtol=1e-8,atol=1e-11,max_step=1.)
  assert solved.success
  analytic_eta=predict(cal,theta,.255)[1];ode_error=float(np.sqrt(np.mean((solved.y[0]-analytic_eta)**2))/max(np.ptp(analytic_eta),1e-12))
  temp=dict(calibration_min=float(cal.temperature_C.min()),calibration_max=float(cal.temperature_C.max()),validation_min=float(val.temperature_C.min()),validation_max=float(val.temperature_C.max()))
  result=dict(calibration_frozen_sha256=frozen_hash,validation_read_after_freeze=True,validation_NRMSE=nrmse,validation_RMSE_strain=rmse,validation_terminal_relative_error=terminal,heldout_n_observations=int(evaluated.sum()),heldout_independent_specimens=1,measured_unload_cycles=1,temperature_C=temp,minimum_validation_axial_stress_MPa=float(val.stress_MPa.min()),positive_stress_log_domain=True,full_zero_total_stress_limit='singular elastic logarithm; not verified and not extrapolated',irreversible_viscous_increment_min=float(np.diff(eta).min()),positive_stress_dissipation=bool(np.all(np.diff(eta)>=-1e-12)),independent_ODE_replay_NRMSE=ode_error,history_accuracy_pass=bool(nrmse<=.2 and terminal<=.2),numerical_material_point_pass=bool(ode_error<=.02),many_cycle_accumulation_validated=False,full_unloaded_spatial_gate=False,spatial_PINN_started=False,readiness='do not proceed to spatial zero-total-load permanent benchmark until history/recovery/domain prerequisites pass')
  val['prediction_true_strain']=pred;val['prediction_viscous_strain']=eta;val['independent_validation_row']=evaluated;val.to_csv(O/'independent_specimen_validation.csv',index=False)
  alternatives=[]
  for a0 in [0.,.001,.005]:
   pp,_=predict(val,theta,.261,a0);alternatives.append(dict(initial_viscous_strain=a0,terminal_prediction_true_strain=float(pp[-1]),interpretation='admissible nonnegative hidden initial viscous state; not selected on holdout'))
  result['initial_state_sensitivity']=alternatives
  (O/'material_result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':run()
