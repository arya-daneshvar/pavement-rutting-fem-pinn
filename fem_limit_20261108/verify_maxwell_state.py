from pathlib import Path
import json,hashlib
import numpy as np
from transverse_fourier_condensed_symmetric import constitutive
from maxwell_state import mobility,effective,advance,energy
P=Path(__file__).resolve().parent;out=P/'maxwell_material_point_001';out.mkdir(exist_ok=False)
C0=constitutive(np.array([3e9]),np.array([.35]))[0];eta=2e11;kappa=10*eta;M=mobility(eta,kappa)
rng=np.random.default_rng(1729);maxconstitutive=maxenergy=0.;mindiss=np.inf
# Arbitrary signed strain histories and inherited states, including reversals.
epsilon=np.zeros(6);p=np.zeros(6)
for i in range(100):
    neweps=rng.normal(0,.002,6);h=10**rng.uniform(-3,3)
    sigma,newp=advance(C0,M,h,neweps,p);oldstress=C0@(epsilon-p)
    identity=np.linalg.norm(sigma-C0@(neweps-newp))/max(np.linalg.norm(sigma),1.)
    de=(neweps-newp)-(epsilon-p);dp=newp-p
    diss=float(sigma@dp);numerical=.5*de@C0@de
    work=float(sigma@(neweps-epsilon));delta=float(energy(C0,neweps,newp)-energy(C0,epsilon,p))
    maxenergy=max(maxenergy,abs(work-delta-diss-numerical)/max(abs(work),abs(delta),abs(diss),1.))
    maxconstitutive=max(maxconstitutive,identity);mindiss=min(mindiss,diss)
    epsilon=neweps;p=newp
# Analytic constant stress, bulk trace, zero-stress rest and state carryover.
stress=np.array([-2e5,-1e5,-5e5,2e4,1e4,-3e4]);h=1234.;dp=h*M@stress
mean=stress[:3].mean();expected=np.r_[h*((stress[:3]-mean)/(2*eta)+mean/(3*kappa)),h*stress[3:]/eta]
newstrain=np.linalg.solve(C0,stress)+p+dp
sigma,newp=advance(C0,M,h,newstrain,p)
constantstress=float(np.linalg.norm(sigma-stress)/np.linalg.norm(stress));analytic=float(np.linalg.norm(dp-expected)/np.linalg.norm(expected))
# Zero stress requires epsilon=p, rather than setting all strain/state to zero.
reststress,restp=advance(C0,M,10000.,newp,newp)
rest_error=float(max(np.max(abs(reststress)),np.max(abs(restp-newp))))
# Independent analytic shear relaxation under fixed total engineering shear.
G=C0[3,3];duration=eta/G;errors=[]
for n in [16,32,64]:
    eps=np.array([0.,0.,0.,.003,0.,0.]);state=np.zeros(6)
    for i in range(n):s,state=advance(C0,M,duration/n,eps,state)
    errors.append(abs(s[3]-G*.003*np.exp(-1))/(G*.003))
orders=[float(np.log2(a/b)) for a,b in zip(errors[:-1],errors[1:])]
elastic=mobility(np.inf,np.inf);es,ep=advance(C0,elastic,1e9,epsilon,p)
elastic_error=float(max(np.max(abs(ep-p)),np.max(abs(es-C0@(epsilon-p)))/max(np.max(abs(es)),1.)))
passed=maxconstitutive<1e-10 and maxenergy<1e-10 and mindiss>=-1e-10 and max(constantstress,analytic,rest_error,elastic_error)<1e-10 and min(orders)>.9
result=dict(passed=bool(passed),constitutive_relative_error=maxconstitutive,backward_Euler_energy_relative_error=maxenergy,min_dissipation= mindiss,constant_stress_relative_error=constantstress,analytic_flow_relative_error=analytic,zero_stress_state_carryover_error=rest_error,elastic_null_error=elastic_error,shear_relaxation_errors=errors,observed_time_orders=orders,clock='generic declared unit; no measured time or exposure history used',field_material_validated=False,mixture_permanent_parameters_identified=False,unloaded_FEM_recovery_verified=False,source_sha256={f:hashlib.sha256((P/f).read_bytes()).hexdigest() for f in ['maxwell_state.py',Path(__file__).name]})
(out/'VERIFICATION.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2));assert passed
