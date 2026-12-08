"""Small-strain continuous 3D HEX8 quasi-static transient solver; no response-basis scaling."""
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
SIGNS=np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]],float)
DEV=np.eye(3)-np.ones((3,3))/3;YEAR=31557600.
def shape(q):
 factors=1+SIGNS*q;N=np.prod(factors,axis=1)/8;dn=np.empty((8,3))
 for j in range(3):dn[:,j]=SIGNS[:,j]*np.prod(factors[:,[k for k in range(3) if k!=j]],axis=1)/8
 return N,dn

def hex_B(coords,q):
 N,dn=shape(np.asarray(q));J=dn.T@coords;det=float(np.linalg.det(J));der=dn@np.linalg.inv(J).T
 if det<=0:raise ValueError('nonpositive HEX8 Jacobian')
 B=np.zeros((6,24))
 for i,(dx,dy,dz) in enumerate(der):
  B[0,3*i]=dx;B[1,3*i+1]=dy;B[2,3*i+2]=dz;B[3,3*i]=dy;B[3,3*i+1]=dx;B[4,3*i+1]=dz;B[4,3*i+2]=dy;B[5,3*i]=dz;B[5,3*i+2]=dx
 return B,det,N

def isotropic(K,G):
 K=np.asarray(K);G=np.asarray(G);C=np.zeros((*G.shape,6,6));C[...,:3,:3]=K[...,None,None]*np.ones((3,3))+2*G[...,None,None]*DEV
 for j in [3,4,5]:C[...,j,j]=G
 return C

def apply(C,e):return np.einsum('eqij,eqj->eqi',C,e,optimize=True)
def devstress(s):
 a=s.copy();a[:,:,:3]-=s[:,:,:3].mean(axis=2)[:,:,None];return a

def dot(a,b,w):return float(np.einsum('eqi,eqi,eq->',a,b,w,optimize=True))
class Mesh:
 def __init__(self,nx,ny,counts,initial_x,station_train,initial_depth,native_x=None):
  self.x=np.linspace(-4,4,nx+1);self.y=np.linspace(0,152.4,ny+1)
  if native_x is not None:
   self.x=np.sort(np.r_[native_x,[v for v in self.x if np.min(abs(np.array(native_x)-v))>.01]])
  self.y=np.sort(np.r_[station_train,[v for v in self.y if np.min(abs(np.array(station_train)-v))>.05]])
  nx=len(self.x)-1;ny=len(self.y)-1;self.nx=nx;self.ny=ny;parts=[];bounds=[0,.2159,.87122,4]
  for i,n in enumerate(counts):
   part=np.linspace(bounds[i],bounds[i+1],n+1);parts.extend(part if i==0 else part[1:])
  self.z=np.array(parts);nz=len(self.z)-1;self.nz=nz
  zz,yy,xx=np.meshgrid(self.z,self.y,self.x,indexing='ij');nodes=np.c_[xx.ravel(),yy.ravel(),zz.ravel()];nom=nodes.copy()
  initial_rows=np.array([np.interp(self.x,initial_x,d,left=0,right=0) for d in initial_depth]);surf=np.array([np.interp(self.y,station_train,initial_rows[:,j]) for j in range(nx+1)]).T
  nodes[:,2]+=np.tile(surf.ravel(),nz+1)*np.repeat(1-self.z/4,(ny+1)*(nx+1))*.001;self.nodes=nodes;self.nom=nom;self.initial_surface_mm=surf
  conn=[];layers=[]
  for k in range(nz):
   for j in range(ny):
    for i in range(nx):
     n=k*(ny+1)*(nx+1)+j*(nx+1)+i;m=n+(ny+1)*(nx+1);conn.append([n,n+1,n+nx+2,n+nx+1,m,m+1,m+nx+2,m+nx+1]);layers.append(int(np.searchsorted(bounds[1:-1],(self.z[k]+self.z[k+1])/2)))
  self.e=np.array(conn);self.layers=np.array(layers);self.dofs=np.stack([3*self.e,3*self.e+1,3*self.e+2],axis=-1).reshape(-1,24);self.nd=3*len(nodes);self.top=np.arange((ny+1)*(nx+1));self.bottom=self.top+nz*(ny+1)*(nx+1)
  left=np.flatnonzero(np.isclose(nodes[:,0],-4));right=np.flatnonzero(np.isclose(nodes[:,0],4));ends=np.flatnonzero(np.isclose(nodes[:,1],0)|np.isclose(nodes[:,1],152.4));fixed=np.unique(np.r_[3*self.bottom,3*self.bottom+1,3*self.bottom+2,3*left,3*right,3*ends+1]);self.fixed=fixed;self.free=np.setdiff1d(np.arange(self.nd),fixed)
  gauss=[(a,b,c) for a in [-1/np.sqrt(3),1/np.sqrt(3)] for b in [-1/np.sqrt(3),1/np.sqrt(3)] for c in [-1/np.sqrt(3),1/np.sqrt(3)]];B=[];W=[];Q=[]
  for e in self.e:
   bb=[];ww=[];qq=[]
   for q in gauss:
    b,d,n=hex_B(nodes[e],q);bb.append(b);ww.append(d);qq.append(n@nom[e])
   B.append(bb);W.append(ww);Q.append(qq)
  self.B=np.array(B);self.w=np.array(W);self.qcoords=np.array(Q);
  divergence=self.B[:,:,:3,:].sum(axis=2);average=np.einsum('eqa,eq->ea',divergence,self.w)/self.w.sum(axis=1)[:,None];self.B[:,:,:3,:]+=(average[:,None,None,:]-divergence[:,:,None,:])/3;
  self.rows=np.broadcast_to(self.dofs[:,:,None],(len(conn),24,24)).ravel();self.cols=np.broadcast_to(self.dofs[:,None,:],(len(conn),24,24)).ravel();self.f=np.zeros(self.nd)
  gp,gw=np.polynomial.legendre.leggauss(8)
  for j in range(ny):
   length=self.y[j+1]-self.y[j]
   for i,(a,b) in enumerate(zip(self.x[:-1],self.x[1:])):
    cuts=sorted(set([a,b]+[v for c in [-.9,.9] for v in [c-.45,c+.45] if a<v<b]));vals=np.zeros(2)
    for lo,hi in zip(cuts[:-1],cuts[1:]):
     xp=(lo+hi)/2+(hi-lo)/2*gp;pr=np.zeros(len(gp))
     for c in [-.9,.9]:pr+=np.where(abs(xp-c)<.45,.5*700e3*(1+np.cos(np.pi*(xp-c)/.45)),0)
     n2=(xp-a)/(b-a);vals+=np.array([np.sum(gw*pr*(1-n2)),np.sum(gw*pr*n2)])*(hi-lo)/2
    for jj in [j,j+1]:
     for ii in [i,i+1]:self.f[3*(jj*(nx+1)+ii)+2]+=vals[ii-i]*length/2
  assert abs(self.f.sum()-700e3*.9*152.4)<1e-5
 def assemble(self,C):
  ke=np.einsum('eqia,eqij,eqjb,eq->eab',self.B,C,self.B,self.w,optimize=True);K=coo_matrix((ke.ravel(),(self.rows,self.cols)),shape=(self.nd,self.nd)).tocsc();lu=splu(K[self.free][:,self.free],permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=0.,options={'SymmetricMode':True});return K,lu
 def rhs(self,stress):
  r=np.einsum('eqia,eqi,eq->ea',self.B,stress,self.w,optimize=True);return np.bincount(self.dofs.ravel(),weights=r.ravel(),minlength=self.nd)
 def strains(self,u):return np.einsum('eqia,ea->eqi',self.B,u[self.dofs],optimize=True)
 def surface(self,u,xquery,yquery):
  nodal=u[3*self.top+2].reshape(self.ny+1,self.nx+1);along=np.array([np.interp(xquery,self.x,row) for row in nodal]);return np.array([np.interp(yquery,self.y,along[:,j]) for j in range(len(xquery))]).T
 def initial(self,xquery,yquery):
  along=np.array([np.interp(xquery,self.x,row) for row in self.initial_surface_mm]);return np.array([np.interp(yquery,self.y,along[:,j]) for j in range(len(xquery))]).T

class Transient:
 def __init__(self,mesh,scenario):
  self.m=mesh;self.sc=scenario;E=np.array(scenario['E_MPa'])[mesh.layers]*1e6;nu=np.array([.35,.30,.35])[mesh.layers];self.Kbulk=np.repeat((E/(3*(1-2*nu)))[:,None],8,axis=1);self.G=np.repeat((E/(2*(1+nu)))[:,None],8,axis=1);self.Gv=self.G/10;self.C0=isotropic(self.Kbulk,self.G);self.Cv=isotropic(np.zeros_like(self.G),self.Gv);self.K0,self.lu0=mesh.assemble(self.C0);self.tau=scenario['tau_year']*YEAR;self.cached_eta=None;self.alg_cache={}
 def simulate(self,theta,time_years,dt_year,xquery,yquery,retain=False):
  m=self.m;AL,AR,ML,MR,duty,etaM=theta;q=m.qcoords;cos=np.cos(np.pi*q[:,:,1]/152.4);strain0=-(AL*(1+ML*cos)*np.exp(-.5*((q[:,:,0]+.9)/.4)**2)+AR*(1+MR*cos)*np.exp(-.5*((q[:,:,0]-.9)/.4)**2))*np.exp(-q[:,:,2]);v=np.zeros((*m.w.shape,6));v[:,:,2]=strain0;v[:,:,0]=-.5*strain0;v[:,:,1]=-.5*strain0;p=np.zeros_like(v);u=np.zeros(m.nd);u[m.free]=self.lu0.solve(m.rhs(apply(self.C0,v))[m.free]);u_reference=u.copy();epsilon=m.strains(u);stress=apply(self.C0,epsilon-v);eta=self.sc['eta_Pa_s']*(1+etaM*cos)*np.array([1.,2.,4.])[m.layers,None];force_scale=m.f.sum()*.03;energy_scale=force_scale*.05;force=0.;cache_h=None;Kalg=None;lu=None;Ca=None;beta=alpha=None
  energy=lambda eps,v,p:.5*dot(eps-v-p,apply(self.C0,eps-v-p),m.w)+.5*dot(v,apply(self.Cv,v),m.w)
  psi=energy(epsilon,v,p);psi_initial=psi;worktotal=Dtotal=Ntotal=0.;maxeq=maxreaction=maxenergy=0.;minD=0.;maxstrain=0.;records=[];profiles=[];norms=[];snapshots=[]
  def checks(sigma,actual_force):
   nonlocal maxeq,maxreaction
   res=m.rhs(sigma)-actual_force*m.f;maxeq=max(maxeq,float(np.linalg.norm(res[m.free])/force_scale));maxreaction=max(maxreaction,float(abs(res[m.fixed[m.fixed%3==2]].sum()+actual_force*m.f.sum())/force_scale))
  checks(stress,0)
  def jump(newforce):
   nonlocal u,epsilon,stress,psi,force,worktotal,maxenergy
   if newforce==force:return
   newu=np.zeros(m.nd);newu[m.free]=self.lu0.solve((newforce*m.f+m.rhs(apply(self.C0,v+p)))[m.free]);new_eps=m.strains(newu);new_stress=apply(self.C0,new_eps-v-p);newpsi=energy(new_eps,v,p);work=.5*(newforce+force)*m.f@(newu-u);worktotal+=work;maxenergy=max(maxenergy,abs(work-(newpsi-psi))/energy_scale);u=newu;epsilon=new_eps;stress=new_stress;psi=newpsi;force=newforce;checks(stress,force)
  profiles.append(m.initial(xquery,yquery));norms.append(dict(stress_rms_Pa=float(np.sqrt(dot(stress,stress,m.w)/m.w.sum())),v_rms=float(np.sqrt(dot(v,v,m.w)/m.w.sum())),p_rms=0.))
  for interval in range(len(time_years)-1):
   jump(duty);duration=time_years[interval+1]-time_years[interval];n=max(1,int(np.ceil(duration/dt_year-1e-10)));h=duration*YEAR/n
   alpha=h/(self.tau+h);beta=1-alpha
   if self.cached_eta!=etaM:self.alg_cache={};self.cached_eta=etaM
   if h not in self.alg_cache:
    Galg=1/(1/self.G+alpha/self.Gv+h/eta);Ca=isotropic(self.Kbulk,Galg);Kalg,lu=m.assemble(Ca);self.alg_cache[h]=(Ca,Kalg,lu)
   Ca,Kalg,lu=self.alg_cache[h]
   for step in range(n):
    oldv=v.copy();oldp=p.copy();oldepsilon=epsilon;oldu=u;oldpsi=psi;ref=beta*v+p;rhs=duty*m.f+m.rhs(apply(Ca,ref));u=np.zeros(m.nd);u[m.free]=lu.solve(rhs[m.free]);epsilon=m.strains(u);stress=apply(Ca,epsilon-ref);ds=devstress(stress);v=beta*oldv;v[:,:,:3]+=alpha*ds[:,:,:3]/(2*self.Gv[:,:,None]);v[:,:,3:]+=alpha*ds[:,:,3:]/self.Gv[:,:,None];p=oldp.copy();p[:,:,:3]+=h*ds[:,:,:3]/(2*eta[:,:,None]);p[:,:,3:]+=h*ds[:,:,3:]/eta[:,:,None];psi=energy(epsilon,v,p);dv=v-oldv;dp=p-oldp;deel=(epsilon-v-p)-(oldepsilon-oldv-oldp);physical=self.tau/h*dot(dv,apply(self.Cv,dv),m.w)+dot(stress,dp,m.w);numerical=.5*dot(deel,apply(self.C0,deel),m.w)+.5*dot(dv,apply(self.Cv,dv),m.w);work=duty*m.f@(u-oldu);worktotal+=work;Dtotal+=physical;Ntotal+=numerical;maxenergy=max(maxenergy,abs(work-(psi-oldpsi)-physical-numerical)/energy_scale);minD=min(minD,physical);checks(stress,duty);maxstrain=max(maxstrain,float(abs(epsilon).max()));records.append((time_years[interval]+(step+1)*h/YEAR,psi,worktotal,Dtotal,Ntotal,float(abs(p).max()),float(abs(v).max())))
   jump(0.);prof=m.initial(xquery,yquery)+1000*m.surface(u-u_reference,xquery,yquery);chord=prof[:,[0]]+(prof[:,[-1]]-prof[:,[0]])*(xquery-xquery[0])[None,:]/(xquery[-1]-xquery[0]);profiles.append(prof-chord);norms.append(dict(stress_rms_Pa=float(np.sqrt(dot(stress,stress,m.w)/m.w.sum())),v_rms=float(np.sqrt(dot(v,v,m.w)/m.w.sum())),p_rms=float(np.sqrt(dot(p,p,m.w)/m.w.sum()))))
   if retain:snapshots.append(dict(u=u.copy(),u_reference=u_reference.copy(),stress=stress.copy(),v=v.copy(),p=p.copy(),strain=epsilon.copy()))
  balance=abs(worktotal-(psi-psi_initial)-Dtotal-Ntotal)/energy_scale
  check=dict(eq_relative=maxeq,reaction_relative=maxreaction,energy_step_relative=maxenergy,energy_global_relative=balance,min_dissipation_J=minD,steps=len(records),max_strain=maxstrain,states_carried_continuously=True,full_3D_constitutive_update=True);check['pass']=bool(max(maxeq,maxreaction,maxenergy,balance)<1e-8 and minD>=-1e-10*energy_scale)
  return dict(profiles_mm=np.array(profiles),norms=norms,checks=check,history=np.array(records),snapshots=snapshots)
