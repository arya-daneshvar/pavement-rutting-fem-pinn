"""Bonded Q9 plane-strain FEM and unloaded permanent-eigenstrain response.

SI units; tensile strain/stress positive; transverse x, downward z.
No historical project solver is imported or modified.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu

def basis(q):
 q=np.asarray(q)
 return np.stack([q*(q-1)/2,1-q*q,q*(q+1)/2],-1),np.stack([q-.5,-2*q,q+.5],-1)

def shape(a,b,dx,dz):
 a,b,dx,dz=np.broadcast_arrays(a,b,dx,dz)
 A,dA=basis(a);D,dD=basis(b)
 N=(D[..., :,None]*A[...,None,:]).reshape(a.shape+(9,))
 nx=(D[..., :,None]*dA[...,None,:]).reshape(a.shape+(9,))*2/dx[...,None]
 nz=(dD[..., :,None]*A[...,None,:]).reshape(a.shape+(9,))*2/dz[...,None]
 B=np.zeros(a.shape+(4,18))
 B[...,0,::2]=nx;B[...,1,1::2]=nz
 B[...,3,::2]=nz;B[...,3,1::2]=nx
 return N,B

def elasticity(E,nu):
 E,nu=np.broadcast_arrays(E,nu);mu=E/(2*(1+nu));lam=E*nu/((1+nu)*(1-2*nu))
 C=np.zeros(E.shape+(4,4));C[...,:3,:3]=lam[...,None,None]
 for j in range(3):C[...,j,j]+=2*mu
 C[...,3,3]=mu
 return C

def outward(start,end,step,growth=1.20):
 a=[start]
 while a[-1]<end-1e-10:
  a.append(min(end,a[-1]+step));step*=growth
 return np.array(a)

class Mesh:
 def __init__(self,config,level=0,extent=24.,homogeneous=False):
  self.config=config;self.level=level;self.extent=extent
  h=.10/2**min(level,2)
  positive=np.unique(np.round(np.r_[np.linspace(0,.60,round(.60/h)+1),np.linspace(.60,1.20,round(.60/(h/(2**max(1,level-1))))+1),np.linspace(1.20,2,round(.80/h)+1),.75,.9,1.05],12))
  positive=np.r_[positive,outward(2,extent/2,h)[1:]]
  self.xc=np.r_[-positive[:0:-1],positive]
  self.zc=[0.];layer=[]
  for k,l in enumerate(config['layers']):
   top=self.zc[-1]
   if l['type']=='subgrade':
    zz=outward(top,extent,.10/2**min(level,2),1.18)
   else:
    htarget=(.02 if l['type']=='hma' else .10)/2**min(level,2)
    zz=np.linspace(top,top+l['thickness_m'],max(1,int(np.ceil(l['thickness_m']/htarget)))+1)
   self.zc.extend(zz[1:]);layer.extend([k]*(len(zz)-1))
  self.zc=np.array(self.zc)
  x=np.sort(np.r_[self.xc,(self.xc[:-1]+self.xc[1:])/2]);z=np.sort(np.r_[self.zc,(self.zc[:-1]+self.zc[1:])/2])
  self.x=x;self.z=z
  xx,zz=np.meshgrid(x,z);self.nodes=np.c_[xx.ravel(),zz.ravel()]
  nx=len(self.xc)-1;nz=len(self.zc)-1;self.nx=nx;self.nz=nz;stride=len(x)
  j,i=np.meshgrid(np.arange(nz),np.arange(nx),indexing='ij');n=(2*j*stride+2*i).ravel()
  self.elements=np.stack([n+dz*stride+dx for dz in range(3) for dx in range(3)],axis=1)
  self.dofs=(2*self.elements[:,:,None]+np.arange(2)).reshape(-1,18)
  self.nd=2*len(self.nodes);self.layer=np.repeat(layer,nx);self.nel=len(self.layer)
  self.dx=np.tile(np.diff(self.xc),nz);self.dz=np.repeat(np.diff(self.zc),nx)
  side=np.flatnonzero(np.isclose(abs(self.nodes[:,0]),extent/2));bottom=np.flatnonzero(np.isclose(self.nodes[:,1],extent))
  self.fixed=np.unique(np.r_[2*side,2*bottom+1]);self.free=np.setdiff1d(np.arange(self.nd),self.fixed)
  gp,gw=np.polynomial.legendre.leggauss(3);self.B=[];self.weights=[]
  for a,wa in zip(gp,gw):
   for b,wb in zip(gp,gw):
    self.B.append(shape(a,b,self.dx,self.dz)[1]);self.weights.append(self.dx*self.dz/4*wa*wb)
  self.B=np.array(self.B);self.weights=np.array(self.weights)
  self.force=np.zeros(self.nd)
  # Higher independent traction quadrature; peak=2*mean prescribed pressure.
  qp,qw=np.polynomial.legendre.leggauss(12)
  for i,(left,right) in enumerate(zip(self.xc[:-1],self.xc[1:])):
   xq=left+(qp+1)*(right-left)/2
   t=sum(np.where(abs(xq-c)<.15,700e3*(1+np.cos(np.pi*(xq-c)/.15)),0.) for c in [-.9,.9])
   for q,w,load in zip(qp,qw,t):
    N,_=shape(q,-1,right-left,self.zc[1]-self.zc[0])
    self.force[self.dofs[i,1::2]]+=N*load*(right-left)/2*w
  self.hma=np.array([l['type']=='hma' for l in config['layers']])[self.layer]
  self.rows=np.broadcast_to(self.dofs[:,:,None],(self.nel,18,18)).ravel()
  self.cols=np.broadcast_to(self.dofs[:,None,:],(self.nel,18,18)).ravel()

 def operator(self,T=21.1,homogeneous=None):
  if homogeneous:
   E=np.full(len(self.config['layers']),homogeneous[0]);nu=np.full(len(E),homogeneous[1])
  else:
   cfg=self.config
   Ehma=np.exp(np.interp(T,cfg['E_temperatures_c'],np.log(cfg['E_hma_pa'])))
   E=np.array([Ehma if l['type']=='hma' else cfg['unbound'][l['type']]['E_pa'] for l in cfg['layers']])
   nu=np.array([.40 if l['type']=='subgrade' else .35 for l in cfg['layers']])
  C=elasticity(E,nu)[self.layer]
  ke=np.einsum('qeia,eij,qejb,qe->eab',self.B,C,self.B,self.weights,optimize=True)
  K=coo_matrix((ke.ravel(),(self.rows,self.cols)),shape=(self.nd,self.nd)).tocsc()
  Kf=K[self.free][:,self.free];scale=1/np.sqrt(Kf.diagonal());D=diags(scale)
  lu=splu((D@Kf@D).tocsc(),permc_spec='MMD_AT_PLUS_A',options={'SymmetricMode':True})
  return Operator(self,C,K,scale,lu)

 def query(self,u,points):
  p=np.asarray(points);ix=np.clip(np.searchsorted(self.xc,p[:,0],side='right')-1,0,self.nx-1);iz=np.clip(np.searchsorted(self.zc,p[:,1],side='right')-1,0,self.nz-1)
  ids=iz*self.nx+ix
  a=2*(p[:,0]-self.xc[ix])/self.dx[ids]-1;b=2*(p[:,1]-self.zc[iz])/self.dz[ids]-1
  N,B=shape(a,b,self.dx[ids],self.dz[ids]);ue=u[self.dofs[ids]]
  return np.einsum('ni,nij->nj',N,ue.reshape(-1,9,2)),np.einsum('nij,nj->ni',B,ue),ids

class Operator:
 def __init__(self,mesh,C,K,scale,lu):self.mesh=mesh;self.C=C;self.K=K;self.scale=scale;self.lu=lu
 def solve(self,f,ep=None):
  m=self.mesh;u=np.zeros(m.nd)
  u[m.free]=self.scale*self.lu.solve(self.scale*f[m.free])
  for _ in range(3):
   r=f-self.K@u
   if np.linalg.norm(r[m.free])/max(np.linalg.norm(f[m.free]),1e-30)<1e-11:break
   u[m.free]+=self.scale*self.lu.solve(self.scale*r[m.free])
  residual=self.K@u-f
  strain=np.einsum('qeia,ea->qei',m.B,u[m.dofs])
  total_work=float(u@f);energy=float(np.einsum('qei,eij,qej,qe->',strain,self.C,strain,m.weights))
  check=dict(equilibrium=float(np.linalg.norm(residual[m.free])/max(np.linalg.norm(f[m.free]),1e-30)),work_energy=abs(energy-total_work)/max(abs(total_work),1e-30),quadrature_matrix_energy=abs(energy-float(u@(self.K@u)))/max(energy,1e-30))
  if ep is None:
   check['vertical_reaction']=float(abs(residual[m.fixed[m.fixed%2==1]].sum()+m.force[1::2].sum())/m.force[1::2].sum())
   check['applied_load']=float(abs(m.force[1::2].sum()-2*700e3*.30)/(2*700e3*.30))
  else:
   sig=np.einsum('eij,qej->qei',self.C,strain-ep)
   phys=np.zeros(m.nd)
   fe=np.einsum('qeia,qei,qe->ea',m.B,sig,m.weights,optimize=True)
   np.add.at(phys,m.dofs.ravel(),fe.ravel())
   check['unloaded_physical_equilibrium']=float(np.linalg.norm(phys[m.free])/max(np.linalg.norm(f[m.free]),1e-30))
  if max(check.values())>1e-8:raise ArithmeticError(str(check))
  return u,strain,check
 def eigen_force(self,ep):
  m=self.mesh;fe=np.einsum('qeia,eij,qej,qe->ea',m.B,self.C,ep,m.weights,optimize=True)
  f=np.zeros(m.nd);np.add.at(f,m.dofs.ravel(),fe.ravel());return f
 def fields(self,u,points,source=None):
  disp,strain,ids=self.mesh.query(u,points);elastic=strain.copy()
  if source is not None:
   _,es,_=self.mesh.query(source,points)
   elastic[:,1]+=np.where(self.mesh.hma[ids],np.maximum(-es[:,1],0),0)
  stress=np.einsum('nij,nj->ni',self.C[ids],elastic)
  return disp,strain,stress

def kernel(mesh,T,ref=None):
 op=mesh.operator(T);loaded,es,checks=op.solve(mesh.force)
 ep=np.zeros_like(es);ep[:,:,1]=-np.maximum(-es[:,:,1],0)*mesh.hma[None,:]
 if ref is None:ref=mesh.operator(21.1)
 permanent,ps,pc=ref.solve(ref.eigen_force(ep),ep)
 return dict(loaded=loaded,permanent=permanent,ep=ep,checks=dict(loaded=checks,unloaded=pc))

def straightedge(x,downward,center,length=1.8288):
 """Self-weight centered rigid straightedge: supporting upper hull at center."""
 left,right=center-length/2,center+length/2
 xx=np.r_[left,x[(x>left)&(x<right)],right];yy=-np.interp(xx,x,downward)
 hull=[]
 for i in range(len(xx)):
  while len(hull)>1:
   a,b=hull[-2:]
   cross=(xx[b]-xx[a])*(yy[i]-yy[a])-(yy[b]-yy[a])*(xx[i]-xx[a])
   if cross>=0:hull.pop()
   else:break
  hull.append(i)
 h=np.array(hull);j=np.clip(np.searchsorted(xx[h],center)-1,0,len(h)-2);a,b=h[j:j+2]
 line=yy[a]+(yy[b]-yy[a])*(xx-xx[a])/(xx[b]-xx[a])
 return float(max(0,np.max(line-yy)))

def scalar(mesh,u):
 x=np.linspace(-1.8288,1.8288,3659);w=mesh.query(u,np.c_[x,np.zeros(len(x))])[0][:,1]
 return np.array([straightedge(x,w,-.9),straightedge(x,w,.9)])*1000

def patch_test():
 dx,dz=.8,.6;x,z=np.meshgrid([.2,.6,1.],[.1,.4,.7]);x=x.ravel();z=z.ravel()
 u=np.c_[.03*x*x+.02*x*z,-.01*z*z+.04*x*z].ravel()
 a,b=.21,-.33;N,B=shape(a,b,dx,dz);px,pz=N@x,N@z
 expected=np.array([.06*px+.02*pz,-.02*pz+.04*px,0,.02*px+.04*pz])
 return dict(quadratic_patch_max_abs=float(np.max(abs(B@u-expected))),partition_unity=float(abs(N.sum()-1)))
