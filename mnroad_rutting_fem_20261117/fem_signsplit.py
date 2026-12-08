"""Successor with sign-split integration of compressive eigenstrain.

Q9 vertical strain is quadratic in xi and linear in eta. At each xi integrate
only the negative-strain eta interval, splitting at its exact polynomial root.
This prevents 3x3 Gauss sampling of max(-epsilon_zz,0) from aliasing the source.
"""
import numpy as np
from fem_refined import Mesh,scalar,shape,straightedge,patch_test

def eigen_force(mesh,ref,loaded,nxi=16):
 ue=loaded[mesh.dofs];fe=np.zeros((mesh.nel,18));gx,wx=np.polynomial.legendre.leggauss(nxi);gz,wz=np.polynomial.legendre.leggauss(3)
 for x,w in zip(gx,wx):
  _,B0=shape(x,-1,mesh.dx,mesh.dz);_,B1=shape(x,1,mesh.dx,mesh.dz)
  low=np.einsum('ei,ei->e',B0[:,1,:],ue);high=np.einsum('ei,ei->e',B1[:,1,:],ue)
  slope=(high-low)/2;root=np.divide(-(high+low)/2,slope,out=np.zeros_like(low),where=abs(slope)>1e-30)
  a=np.full(mesh.nel,-1.);b=np.ones(mesh.nel)
  b[(low<0)&(high>=0)]=root[(low<0)&(high>=0)]
  a[(low>=0)&(high<0)]=root[(low>=0)&(high<0)]
  active=mesh.hma&((low<0)|(high<0));b[~active]=a[~active]
  for z,v in zip(gz,wz):
   eta=(a+b)/2+(b-a)/2*z;_,B=shape(x,eta,mesh.dx,mesh.dz)
   ezz=np.einsum('ei,ei->e',B[:,1,:],ue);ep=np.minimum(ezz,0)*active
   stress=ref.C[:,:,1]*ep[:,None]
   weight=mesh.dx*mesh.dz/4*(b-a)/2*w*v
   fe+=np.einsum('eia,ei,e->ea',B,stress,weight,optimize=True)
 f=np.zeros(mesh.nd);np.add.at(f,mesh.dofs.ravel(),fe.ravel());return f

def permanent_solve(ref,f):
 m=ref.mesh;u=np.zeros(m.nd)
 u[m.free]=ref.scale*ref.lu.solve(ref.scale*f[m.free])
 for _ in range(3):
  r=f-ref.K@u
  if np.linalg.norm(r[m.free])/np.linalg.norm(f[m.free])<1e-11:break
  u[m.free]+=ref.scale*ref.lu.solve(ref.scale*r[m.free])
 es=np.einsum('qeia,ea->qei',m.B,u[m.dofs]);sig=np.einsum('eij,qej->qei',ref.C,es)
 fe=np.einsum('qeia,qei,qe->ea',m.B,sig,m.weights,optimize=True)
 phys=np.zeros(m.nd);np.add.at(phys,m.dofs.ravel(),fe.ravel());phys-=f
 work=float(u@f);energy=float(np.einsum('qei,qei,qe->',es,sig,m.weights))
 check=dict(equilibrium=float(np.linalg.norm((ref.K@u-f)[m.free])/np.linalg.norm(f[m.free])),unloaded_physical_equilibrium=float(np.linalg.norm(phys[m.free])/np.linalg.norm(f[m.free])),work_energy=abs(energy-work)/max(abs(work),1e-30))
 if max(check.values())>1e-8:raise ArithmeticError(str(check))
 return u,es,check

def kernel(mesh,T,ref=None):
 if ref is None:ref=mesh.operator(21.1)
 op=ref if abs(T-21.1)<1e-10 else mesh.operator(T)
 loaded,es,checks=op.solve(mesh.force)
 f=eigen_force(mesh,ref,loaded)
 permanent,ps,pc=permanent_solve(ref,f)
 return dict(loaded=loaded,permanent=permanent,checks=dict(loaded=checks,unloaded=pc),eigen_force=f)
