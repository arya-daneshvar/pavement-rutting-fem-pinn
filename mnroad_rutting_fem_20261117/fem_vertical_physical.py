"""Translation-stable variational solve with retained high/low displacement.

Uses the prior LTPP campaign's successful numerical principle: evaluate
strain from local differences, refine physical forces, retain low bits.
The existing LTPP implementation and its archived sources are unchanged.
"""
import numpy as np
from fem_vertical_ref import Mesh as BaseMesh,shape as base_shape,basis,scalar,straightedge,patch_test

class State:
 def __init__(self,high,low=None):self.high=high;self.low=np.zeros_like(high) if low is None else low
 def __array__(self,dtype=None,copy=None):return np.asarray(self.high+self.low,dtype=dtype)

def shape(a,b,dx,dz):
 N,B=base_shape(a,b,dx,dz)
 B[...,16]=-B[...,:16:2].sum(axis=-1)
 B[...,17]=-B[...,1:17:2].sum(axis=-1)
 return N,B

def local(state,dofs):
 if not isinstance(state,State):state=State(state)
 a=state.high[dofs].copy();b=state.low[dofs].copy()
 for v in [a,b]:
  v[...,::2]-=v[...,16,None]
  v[...,1::2]-=v[...,17,None]
 return a,b

def strain_tensor(mesh,state,a,b,ids=None):
 """Differentiate along each tensor-product row/column before averaging.

 A tall, narrow far-field element must annihilate constants on each row,
 rather than cancel large vertical variations in a flattened B dot product.
 """
 if not isinstance(state,State):state=State(state)
 if ids is None:ids=np.arange(mesh.nel)
 A,da=basis(np.broadcast_to(a,len(ids)));D,dd=basis(np.broadcast_to(b,len(ids)))
 result=np.zeros((len(ids),4))
 for part in [state.high,state.low]:
  v=part[mesh.dofs[ids]].reshape(-1,3,3,2)
  dx=(v[:,:,0,:]-v[:,:,1,:])*da[:,0,None,None]+(v[:,:,2,:]-v[:,:,1,:])*da[:,2,None,None]
  dx=np.einsum('ni,nij->nj',D,dx)*2/mesh.dx[ids,None]
  dz=(v[:,0,:,:]-v[:,1,:,:])*dd[:,0,None,None]+(v[:,2,:,:]-v[:,1,:,:])*dd[:,2,None,None]
  dz=np.einsum('ni,nij->nj',A,dz)*2/mesh.dz[ids,None]
  result[:,0]+=dx[:,0];result[:,1]+=dz[:,1];result[:,3]+=dx[:,1]+dz[:,0]
 return result

class Mesh(BaseMesh):
 def __init__(self,*a,**kw):
  super().__init__(*a,**kw)
  self.B[:,:, :,16]=-self.B[:,:,:,:16:2].sum(axis=-1)
  self.B[:,:, :,17]=-self.B[:,:,:,1:17:2].sum(axis=-1)
 def operator(self,*a,**kw):
  op=super().operator(*a,**kw)
  return PhysicalOperator(op)
 def query(self,state,points):
  if not isinstance(state,State):state=State(state)
  p=np.asarray(points);ix=np.clip(np.searchsorted(self.xc,p[:,0],side='right')-1,0,self.nx-1);iz=np.clip(np.searchsorted(self.zc,p[:,1],side='right')-1,0,self.nz-1)
  ids=iz*self.nx+ix;a=2*(p[:,0]-self.xc[ix])/self.dx[ids]-1;b=2*(p[:,1]-self.zc[iz])/self.dz[ids]-1
  N,B=shape(a,b,self.dx[ids],self.dz[ids]);dofs=self.dofs[ids]
  disp=np.einsum('ni,nij->nj',N,state.high[dofs].reshape(-1,9,2))+np.einsum('ni,nij->nj',N,state.low[dofs].reshape(-1,9,2))
  strain=strain_tensor(self,state,a,b,ids)
  return disp,strain,ids

class PhysicalOperator:
 def __init__(self,op):self.__dict__.update(op.__dict__)
 def eigen_force(self,ep):
  m=self.mesh;fe=np.einsum('qeia,eij,qej,qe->ea',m.B,self.C,ep,m.weights,optimize=True)
  fe[:,16]=-fe[:,:16:2].sum(axis=1);fe[:,17]=-fe[:,1:17:2].sum(axis=1)
  f=np.zeros(m.nd);np.add.at(f,m.dofs.ravel(),fe.ravel());return f
 def action(self,u):
  m=self.mesh;gp,_=np.polynomial.legendre.leggauss(3)
  strain=np.array([strain_tensor(m,u,a,b) for a in gp for b in gp])
  stress=np.einsum('eij,qej->qei',self.C,strain)
  fe=np.einsum('qeia,qei,qe->ea',m.B,stress,m.weights,optimize=True)
  fe[:,16]=-fe[:,:16:2].sum(axis=1);fe[:,17]=-fe[:,1:17:2].sum(axis=1)
  f=np.zeros(m.nd);np.add.at(f,m.dofs.ravel(),fe.ravel())
  energy=float(np.einsum('qei,qei,qe->',strain,stress,m.weights))
  return f,strain,energy
 def solve(self,f,external=True):
  m=self.mesh;hi=np.zeros(m.nd);hi[m.free]=self.scale*self.lu.solve(self.scale*f[m.free]);u=State(hi)
  trace=[]
  for _ in range(12):
   internal,es,energy=self.action(u);r=f-internal;ratio=float(np.linalg.norm(r[m.free])/max(np.linalg.norm(f[m.free]),1e-30));trace.append(ratio)
   if ratio<1e-10:break
   du=np.zeros(m.nd);du[m.free]=self.scale*self.lu.solve(self.scale*r[m.free])
   candidate=u.high+du;b=candidate-u.high;err=(u.high-(candidate-b))+(du-b)+u.low
   high=candidate+err;low=(candidate-high)+err;u=State(high,low)
  internal,es,energy=self.action(u);r=internal-f;work=float(u.high@f+u.low@f)
  check=dict(physical_equilibrium=float(np.linalg.norm(r[m.free])/max(np.linalg.norm(f[m.free]),1e-30)),work_energy=abs(energy-work)/max(abs(work),1e-30))
  if external:
   check['vertical_reaction']=float(abs(r[m.fixed[m.fixed%2==1]].sum()+f[1::2].sum())/abs(f[1::2].sum()))
   check['applied_load']=float(abs(f[1::2].sum()-2*700e3*.3)/(2*700e3*.3))
  if max(check.values())>1e-8:raise ArithmeticError(str(dict(check,refinement_trace=trace)))
  check['refinement_trace']=trace
  check['matrix_residual_diagnostic']=float(np.linalg.norm((self.K@u.high+self.K@u.low-f)[m.free])/max(np.linalg.norm(f[m.free]),1e-30))
  return u,es,check
 def fields(self,u,points,source=None):
  disp,strain,ids=self.mesh.query(u,points);elastic=strain.copy()
  if source is not None:
   _,es,_=self.mesh.query(source,points);elastic[:,1]+=np.where(self.mesh.hma[ids],np.maximum(-es[:,1],0),0)
  return disp,strain,np.einsum('nij,nj->ni',self.C[ids],elastic)

def eigen_force(mesh,ref,loaded,nxi=16):
 fe=np.zeros((mesh.nel,18));gx,wx=np.polynomial.legendre.leggauss(nxi);gz,wz=np.polynomial.legendre.leggauss(3)
 def ezz(x,z):return strain_tensor(mesh,loaded,x,z)[:,1]
 for x,w in zip(gx,wx):
  _,B0=shape(x,-1,mesh.dx,mesh.dz);_,B1=shape(x,1,mesh.dx,mesh.dz)
  low=ezz(x,-1);high=ezz(x,1);slope=(high-low)/2;root=np.divide(-(high+low)/2,slope,out=np.zeros_like(low),where=abs(slope)>1e-30)
  a=np.full(mesh.nel,-1.);b=np.ones(mesh.nel);positive=(low<0)&(high>=0);negative=(low>=0)&(high<0)
  b[positive]=root[positive];a[negative]=root[negative];active=mesh.hma&((low<0)|(high<0));b[~active]=a[~active]
  for z,v in zip(gz,wz):
   eta=(a+b)/2+(b-a)/2*z;_,B=shape(x,eta,mesh.dx,mesh.dz);ep=np.minimum(ezz(x,eta),0)*active
   stress=ref.C[:,:,1]*ep[:,None];weight=mesh.dx*mesh.dz/4*(b-a)/2*w*v
   fe+=np.einsum('eia,ei,e->ea',B,stress,weight,optimize=True)
 fe[:,16]=-fe[:,:16:2].sum(axis=1);fe[:,17]=-fe[:,1:17:2].sum(axis=1)
 f=np.zeros(mesh.nd);np.add.at(f,mesh.dofs.ravel(),fe.ravel());return f

def kernel(mesh,T,ref=None):
 if ref is None:ref=mesh.operator(21.1)
 op=ref if abs(T-21.1)<1e-10 else mesh.operator(T)
 loaded,es,checks=op.solve(mesh.force);f=eigen_force(mesh,ref,loaded)
 permanent,ps,pc=ref.solve(f,external=False)
 return dict(loaded=loaded,permanent=permanent,checks=dict(loaded=checks,unloaded=pc),eigen_force=f,loaded_C=op.C)
