"""Connected graded seven-layer HEX8 local patch, SI units, B-bar volumetric projection.
Geometry/elasticity concepts attributed in PROTOCOL.json. No historical module imports.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np,time,gc
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
from scipy.interpolate import RegularGridInterpolator
from material import elasticity,rate,equivalent
from contact import axle_load
from runtime import preflight
SIGNS=np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]],float)
def shape(q):
 factors=1+SIGNS*np.asarray(q);N=np.prod(factors,axis=1)/8;dn=np.empty((8,3))
 for j in range(3):dn[:,j]=SIGNS[:,j]*np.prod(factors[:,[k for k in range(3) if k!=j]],axis=1)/8
 return N,dn
def geometry_B(coords,q):
 N,dn=shape(q);J=np.einsum('ia,eib->eab',dn,coords);det=np.linalg.det(J)
 if (det<=0).any():raise ValueError('nonpositive Jacobian')
 der=np.einsum('ia,eba->eib',dn,np.linalg.inv(J));B=np.zeros((len(coords),6,24))
 for i in range(8):
  dx,dy,dz=der[:,i].T;B[:,0,3*i]=dx;B[:,1,3*i+1]=dy;B[:,2,3*i+2]=dz;B[:,3,3*i]=dy;B[:,3,3*i+1]=dx;B[:,4,3*i+1]=dz;B[:,4,3*i+2]=dy;B[:,5,3*i]=dz;B[:,5,3*i+2]=dx
 return B,det,N

def grid(half,core,h):
 # Core grid stays unchanged when a domain boundary is extended.
 central=np.linspace(-core,core,int(np.ceil(2*core/h))+1);positive=list(central[central>=0]);v=core;step=h
 while v<half-1e-10:
  step*=1.65;v=min(half,v+step);positive.append(v)
 return np.unique(np.round(np.r_[central,-np.array(positive),positive],12))
class Mesh:
 def __init__(self,h=.4,ac=1,ub=1,sub=3,W=8,L=12,D=4):
  self.x=grid(W/2,1.6,h);self.y=grid(L/2,3.2,h);bounds=[0,.05334,.09144,.11684,.18034,.26416,.381];z=[]
  for i,(a,b) in enumerate(zip(bounds[:-1],bounds[1:])):z.extend(np.linspace(a,b,(ac if i<5 else ub)+1)[:-1])
  # Far-depth levels remain unchanged under extension.
  z.extend(np.linspace(.381,4,sub+1));d=4
  while d<D-1e-10:d=min(D,d+max(1.,(d-.381)*.7));z.append(d)
  self.z=np.unique(z);self.nx=len(self.x)-1;self.ny=len(self.y)-1;self.nz=len(self.z)-1;nx,ny,nz=self.nx,self.ny,self.nz;self.nd=3*(nx+1)*(ny+1)*(nz+1)
  self.resource=preflight(nx*ny*nz,self.nd)
  zz,yy,xx=np.meshgrid(self.z,self.y,self.x,indexing='ij');self.nodes=np.c_[xx.ravel(),yy.ravel(),zz.ravel()];k,j,i=np.meshgrid(np.arange(nz),np.arange(ny),np.arange(nx),indexing='ij');node=(k*(ny+1)*(nx+1)+j*(nx+1)+i).ravel();stride=(nx+1)*(ny+1)
  self.e=np.stack([node,node+1,node+nx+2,node+nx+1,node+stride,node+stride+1,node+stride+nx+2,node+stride+nx+1],axis=1);self.dofs=(3*self.e[:,:,None]+np.arange(3)).reshape(-1,24);self.layer=np.repeat(np.searchsorted(bounds[1:],(self.z[:-1]+self.z[1:])/2),nx*ny);self.top=np.arange(stride);bottom=self.top+nz*stride
  edges=np.flatnonzero(np.isclose(abs(self.nodes[:,0]),W/2));ends=np.flatnonzero(np.isclose(abs(self.nodes[:,1]),L/2));self.fixed=np.unique(np.r_[3*bottom,3*bottom+1,3*bottom+2,3*edges,3*ends+1]);self.free=np.setdiff1d(np.arange(self.nd),self.fixed)
  bs=[];ws=[];coords=[]
  for gp in np.array(np.meshgrid(*[[-1/np.sqrt(3),1/np.sqrt(3)]]*3)).reshape(3,-1).T:
   b,w,N=geometry_B(self.nodes[self.e],gp);bs.append(b);ws.append(w);coords.append(np.einsum('i,eij->ej',N,self.nodes[self.e]))
  self.B=np.stack(bs,axis=1);self.w=np.stack(ws,axis=1);self.coords=np.stack(coords,axis=1)
  div=self.B[:,:,:3,:].sum(axis=2);average=np.einsum('eqa,eq->ea',div,self.w)/self.w.sum(axis=1)[:,None];self.B[:,:,:3,:]+=(average[:,None,None,:]-div[:,:,None,:])/3
 def strain(self,u):return np.einsum('eqia,ea->eqi',self.B,u[self.dofs],optimize=True)
 def rhs(self,stress):
  local=np.einsum('eqia,eqi,eq->ea',self.B,stress,self.w,optimize=True);return np.bincount(self.dofs.ravel(),weights=local.ravel(),minlength=self.nd)
 def surface(self,u,points):return RegularGridInterpolator((self.y,self.x),u[3*self.top+2].reshape(self.ny+1,self.nx+1))(points[:,[1,0]])
class Body:
 def __init__(self,m,E,nu):
  self.m=m;self.C=elasticity(np.asarray(E)[m.layer],np.asarray(nu)[m.layer]);start=time.monotonic();ne=len(m.e)
  # Chunk assembly avoids full-mesh 24x24 row/col temporaries.
  K=None
  for lo in range(0,ne,500):
   sl=slice(lo,min(ne,lo+500));ke=np.einsum('eqia,eij,eqjb,eq->eab',m.B[sl],self.C[sl],m.B[sl],m.w[sl],optimize=True);d=m.dofs[sl];rows=np.broadcast_to(d[:,:,None],ke.shape).ravel();cols=np.broadcast_to(d[:,None,:],ke.shape).ravel();part=coo_matrix((ke.ravel(),(rows,cols)),shape=(m.nd,m.nd)).tocsc();K=part if K is None else K+part
  self.K=K;self.lu=splu(K[m.free][:,m.free],permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=0.,options={'SymmetricMode':True});self.factor_seconds=time.monotonic()-start
 def stress(self,e):return np.einsum('eij,eqj->eqi',self.C,e,optimize=True)
 def equilibrate(self,p,f):
  m=self.m;rhs=f+m.rhs(self.stress(p));u=np.zeros(m.nd);u[m.free]=self.lu.solve(rhs[m.free]);eps=m.strain(u);s=self.stress(eps-p);return u,eps,s
 def energy(self,eps,p):return .5*float(np.einsum('eqi,eqi,eq->',eps-p,self.stress(eps-p),self.m.w,optimize=True))
 def checks(self,s,f):
  m=self.m;r=m.rhs(s)-f;return float(np.linalg.norm(r[m.free])/80000),float(abs(r[m.fixed[m.fixed%3==2]].sum()+f[2::3].sum())/80000)
 def passage(self,dt,A=1e-5,n=2,coupled=True,travel=3.,speed=25.,output_callback=None):
  m=self.m;p=np.zeros((len(m.e),8,6));f=axle_load(m,-travel);u,eps,s=self.equilibrate(p,f);psi=self.energy(eps,p);initial_psi=psi;work=diss=alg=0.;maxeq=maxreact=maxenergy=0.;min_diss=0.;steps=0;iterations=0;peak=None
  N=int(np.ceil(2*travel/speed/dt));dt=2*travel/speed/N;times=np.linspace(0,2*travel/speed,N+1);ac=m.layer<5
  def snap():return {'u':u.copy(),'stress':s.copy(),'strain':eps.copy(),'p':p.copy()}
  for i,t in enumerate(times[1:]):
   f1=axle_load(m,-travel+speed*t);p0=p;u0=u;eps0=eps;s0=s;psi0=psi
   # Implicit midpoint is a contraction at the reference mobility/dt. Save failed iterations.
   p1=p0.copy()
   for it in range(20 if coupled else 1):
    u1,eps1,s1=self.equilibrate(p1 if coupled else np.zeros_like(p1),f1)
    sm=.5*(s0+s1) if coupled else .5*(self.equilibrate(np.zeros_like(p1),f)[2]+s1)
    dp=dt*rate(sm,A=A,n=n);dp[~ac]=0;newp=p0+dp
    error=np.max(abs(newp-p1));p1=newp;iterations+=1
    if error<1e-15:break
   else:
    if coupled:raise RuntimeError('midpoint nonlinear contraction did not converge')
   p=p1;u,eps,s=self.equilibrate(p,f1);psi=self.energy(eps,p);physical=float(np.einsum('eqi,eqi,eq->',.5*(s0+s),p-p0,m.w,optimize=True));external=float(.5*(f+f1)@(u-u0));defect=external-(psi-psi0)-physical
   # Midpoint has no algorithmic dissipation; remainder is a diagnostic error, never subtracted to force balance.
   work+=external;diss+=physical;min_diss=min(min_diss,physical);maxenergy=max(maxenergy,abs(defect)/800.);eq,reaction=self.checks(s,f1);maxeq=max(maxeq,eq);maxreact=max(maxreact,reaction);steps+=1;f=f1
   if not np.isfinite(p).all() or equivalent(p).max()>.02:raise RuntimeError('nonfinite/2% permanent strain validity stop')
   if peak is None or abs(-travel+speed*t)<peak[0]:peak=(abs(-travel+speed*t),snap())
   if output_callback and i%50==0:output_callback(i,N)
  # Instantaneous unload with p frozen; trapezoidal work exactly balances quadratic energy.
  end_loaded=snap();f0=f;u0=u;psi0=psi;u,eps,s=self.equilibrate(p,np.zeros(m.nd));psi=self.energy(eps,p);unload_work=float(.5*f0@(u-u0));work+=unload_work;maxenergy=max(maxenergy,abs(unload_work-(psi-psi0))/800.);eq,reaction=self.checks(s,np.zeros(m.nd));maxeq=max(maxeq,eq);maxreact=max(maxreact,reaction)
  result={'steps':steps,'dt_s':dt,'iterations':iterations,'factorizations':1,'free_residual_relative':maxeq,'reaction_relative':maxreact,'energy_step_relative':maxenergy,'energy_global_relative':abs(work-(psi-initial_psi)-diss)/800.,'physical_dissipation_J':diss,'algorithmic_dissipation_J':alg,'min_step_dissipation_J':min_diss,'max_equivalent_p':float(equivalent(p).max()),'A_per_s':A,'n':n,'coupled':coupled,'work_J':work,'strain_energy_J':psi}
  result['algebraic_pass']=max(maxeq,maxreact)<1e-8 and max(result['energy_global_relative'],maxenergy)<=1e-6 and min_diss>=-1e-8
  return {'peak':peak[1],'loaded_end':end_loaded,'unload':snap(),'recovery':snap()},result
