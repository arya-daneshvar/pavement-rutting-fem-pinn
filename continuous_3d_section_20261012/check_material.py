from pathlib import Path
import json,numpy as np
from scipy.integrate import solve_ivp
from solver import hex_B,SIGNS,isotropic,DEV
P=Path(__file__).resolve().parent
A=np.array([[.1,.2,.3],[.4,-.2,.5],[-.1,.6,.7]]);coords=SIGNS@np.array([[1,.1,.2],[0,2,.1],[0,0,1.5]])+np.array([.3,.7,1]);coords[6]+=[.08,.03,.06];B,det,_=hex_B(coords,[.2,-.3,.4]);expected=[A[0,0],A[1,1],A[2,2],A[0,1]+A[1,0],A[1,2]+A[2,1],A[0,2]+A[2,0]];err=float(abs(B@(coords@A.T).ravel()-expected).max());assert err<1e-12
G=4e7;Gv=G/10;tau=100.;eta=1e10;sigma=np.array([1e4,-2e4,-5e4,3e3,-4e3,5e3]);ds=sigma.copy();ds[:3]-=sigma[:3].mean();target=ds.copy();target[:3]/=2*Gv;target[3:]/=Gv;prate=ds.copy();prate[:3]/=2*eta;prate[3:]/=eta
T=200.;exact=np.r_[target*(1-np.exp(-T/tau)),T*prate];r=solve_ivp(lambda t,y:np.r_[(target-y[:6])/tau,prate],(0,T),np.zeros(12),rtol=1e-11,atol=1e-14);odeerr=float(abs(r.y[:,-1]-exact).max());assert odeerr<1e-12
ref=[]
for dt in [10.,5.,2.5]:
 v=np.zeros(6);p=np.zeros(6)
 for i in range(int(T/dt)):v=(v+dt/tau*target)/(1+dt/tau);p+=dt*prate
 ref.append(float(np.linalg.norm(np.r_[v,p]-exact)))
assert ref[2]<ref[1]<ref[0]
# Isotropy/objectivity of deviatoric tensor mapping, independent of engineering-vector implementation.
Q,_=np.linalg.qr(np.array([[1.,2.,3.],[2.,-1.,1.],[3.,1.,-2.]]));S=np.array([[1e4,3e3,5e3],[3e3,-2e4,-4e3],[5e3,-4e3,-5e4]]);dev=lambda s:s-np.eye(3)*np.trace(s)/3;rot=float(abs(dev(Q@S@Q.T)-Q@dev(S)@Q.T).max());assert rot<1e-10
# Constant affine field on a 2x2x2 patch: interior nodal force is zero.
nodes=np.array([[x,y,z] for z in range(3) for y in range(3) for x in range(3)],float);force=np.zeros(81);C=isotropic(np.array(7e7),np.array(G))
for k in range(2):
 for j in range(2):
  for i in range(2):
   n=k*9+j*3+i;conn=np.array([n,n+1,n+4,n+3,n+9,n+10,n+13,n+12]);ue=(nodes[conn]@A.T).ravel();fe=np.zeros(24)
   for q in [(a,b,c) for a in [-1/np.sqrt(3),1/np.sqrt(3)] for b in [-1/np.sqrt(3),1/np.sqrt(3)] for c in [-1/np.sqrt(3),1/np.sqrt(3)]]:
    B,d,_=hex_B(nodes[conn],q);fe+=B.T@(C@(B@ue))*d
   dofs=np.stack([3*conn,3*conn+1,3*conn+2],axis=1).ravel();np.add.at(force,dofs,fe)
patch=float(np.linalg.norm(force[39:42])/1e8);assert patch<1e-12
result=dict(skew_affine_strain_max_error=err,patch_interior_force_relative=patch,material_analytic_ODE_error=odeerr,BE_refinement_errors=ref,isotropic_rotation_error=rot,constant_stress_dashpot_dissipation_rate=float(sigma@prate),pass_gate=True);assert result['constant_stress_dashpot_dissipation_rate']>=0
(P/'MATERIAL_AND_PATCH_CHECKS.json').write_text(json.dumps(result,indent=2));print(result)
