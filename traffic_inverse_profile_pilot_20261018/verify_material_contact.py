import numpy as np
from scipy.integrate import solve_ivp
from material import *
from patch_fem import geometry_B,SIGNS
from contact import patch_load,axle_load
from runtime import save,record

def main():
 rng=np.random.default_rng(20261018);s=rng.normal(size=(40,6))*1e6;checks={};errors={}
 for n in [1,2]:
  r=rate(s,n=n);checks[f'dissipation_n{n}']=bool(np.all(np.sum(s*r,axis=-1)>=-1e-8));eps=.1;grad=np.empty_like(s)
  for j in range(6):
   dx=np.zeros_like(s);dx[:,j]=eps;grad[:,j]=(potential(s+dx,n=n)-potential(s-dx,n=n))/(2*eps)
  err=np.linalg.norm(grad-r)/np.linalg.norm(r);errors[f'potential_gradient_n{n}']=err;checks[f'gradient_n{n}']=err<1e-6
  Q,_=np.linalg.qr(rng.normal(size=(3,3)));rot=np.einsum('ij,ejk,lk->eil',Q,tensor(s),Q);rr=rate(voigt(rot),n=n);expected=np.einsum('ij,ejk,lk->eil',Q,tensor(r,True),Q);err=np.linalg.norm(tensor(rr,True)-expected)/np.linalg.norm(expected);errors[f'rotation_n{n}']=err;checks[f'rotation_n{n}']=err<1e-12
 checks['zero_q_no_nan']=bool(np.isfinite(rate(np.zeros((2,6)))).all());checks['tension_no_volume']=bool(abs(rate(np.ones((1,6))*np.array([1e6,1e6,1e6,0,0,0]))[:,:3].sum())<1e-15)
 checks['rest_frozen']=bool(np.array_equal(rate(s,event=False),np.zeros_like(s)))
 # Independent pure shear constant-stress solution: gamma_dot=3*A*tau/q0 (n=1).
 tau=2e5;A=1e-5;q0=1e6;T=.2;ss=np.array([[0.,0.,0.,tau,0,0]]);expected=3*A*tau/q0*T;actual=rate(ss,A=A,n=1)[0,3]*T;checks['constant_stress_shear']=abs(actual/expected-1)<1e-12
 # Independent fixed-total-shear relaxation gamma_p exact for n=1 and independent adaptive ODE for n=2.
 G=3e9;gamma=.001;duration=.01
 for n in [1,2]:
  def fun(t,p):return rate(np.array([[0.,0.,0.,G*(gamma-p[0]),0.,0.]]),A=A,n=n)[0,3:4]
  reference=solve_ivp(fun,[0,duration],[0.],rtol=1e-12,atol=1e-16).y[0,-1]
  if n==1:checks['analytic_shear_relaxation']=abs(reference/(gamma*(1-np.exp(-3*A*G/q0*duration)))-1)<1e-8
  p=0.;dt=duration/1000
  for _ in range(1000):
   pn=p
   for it in range(15):
    nxt=p+dt*fun(0,[(p+pn)/2])[0]
    if abs(nxt-pn)<1e-18:pn=nxt;break
    pn=nxt
   p=pn
  err=abs(p-reference)/max(abs(reference),1e-20);errors[f'pulse_unload_n{n}']=err;checks[f'pulse_unload_n{n}']=err<1e-6
 # Skew map affine and finite difference shape gradients.
 coords=SIGNS@np.array([[1,.1,.2],[0,2,.1],[0,0,1.5]])+np.array([.3,.7,1]);coords[6]+=[.08,.03,.06];affine=np.array([[.1,.2,.3],[.4,-.2,.5],[-.1,.6,.7]])
 b,w,_=geometry_B(coords[None],[.2,-.3,.4]);expected=np.array([.1,-.2,.7,.6,1.1,.2]);errors['affine']=float(np.max(abs(b[0]@(coords@affine.T).ravel()-expected)));checks['affine']=errors['affine']<1e-8
 checks['rigid']=np.max(abs(b[0]@np.tile([.02,-.04,.01],8)))<1e-8;rot=np.array([[0,-.2,.3],[.2,0,-.4],[-.3,.4,0]]);checks['rigid_rotation']=np.max(abs(b[0]@(coords@rot.T).ravel()))<1e-8
 class ContactMesh:pass
 m=ContactMesh();m.x=np.array([-4.,-1.1,-.9,-.7,0,.7,.9,1.1,4]);m.y=np.array([-6.,-.2,0,.2,6]);m.nx=len(m.x)-1;m.ny=len(m.y)-1;m.nd=3*len(m.x)*len(m.y);yy,xx=np.meshgrid(m.y,m.x,indexing='ij');node_x=xx.ravel();node_y=yy.ravel()
 for yc in [0.,.123,5.99]:
  vals=[]
  for order in [2,4]:
   f=patch_load(m,40000,.9,yc,order=order);fz=f[2::3];side=np.sqrt(40000/700000);lo=max(-6,yc-side/2);hi=min(6,yc+side/2);expected_force=700000*side*(hi-lo);cx=.9;cy=(hi+lo)/2
   errors[f'force_{yc}_{order}']=abs(fz.sum()-expected_force)/40000
   checks[f'force_moment_{yc}_{order}']=max(abs(fz.sum()-expected_force),abs(fz@node_x-expected_force*cx),abs(fz@node_y-expected_force*cy)) /40000 <1e-6;vals.append(fz.sum())
  checks[f'quadrature_{yc}']=abs(vals[0]-vals[1])/40000<1e-6
 # Assembled affine patch, independent quadrature.
 nodes=np.array([[x,y,z] for z in range(3) for y in range(3) for x in range(3)],float);force=np.zeros(81);C=elasticity(np.array(1e8),np.array(.3))
 for k in range(2):
  for j in range(2):
   for i in range(2):
    n=k*9+j*3+i;e=np.array([n,n+1,n+4,n+3,n+9,n+10,n+13,n+12]);fe=np.zeros(24)
    for gp in np.array(np.meshgrid(*[[-1/np.sqrt(3),1/np.sqrt(3)]]*3)).reshape(3,-1).T:
     bb,ww,_=geometry_B(nodes[e][None],gp);fe+=bb[0].T@(C@(bb[0]@(nodes[e]@affine.T).ravel()))*ww[0]
    np.add.at(force,(3*e[:,None]+np.arange(3)).ravel(),fe)
 checks['assembled_patch']=np.linalg.norm(force[39:42])/1e8<1e-8
 checks={k:bool(v) for k,v in checks.items()};save('MATERIAL_CONTACT_ELEMENT_VERIFICATION.json',{'checks':checks,'errors':errors,'pass':all(checks.values())});record('material_contact_element','pass' if all(checks.values()) else 'fail',checks=len(checks));assert all(checks.values()),checks
 print('PASS',len(checks),errors)
if __name__=='__main__':main()
