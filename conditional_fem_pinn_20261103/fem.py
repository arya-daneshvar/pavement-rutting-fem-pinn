"""Array-assembled Q4 model; same equations as preserved run 20261102.

No Python-object global COO lists or stored quadrature arrays. Rectangular
element B matrices are evaluated analytically and assembled by element row.
Coordinates/displacements are x transverse, z downward, in SI units.
"""
from pathlib import Path
import sys,gc
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from pde_pinn_elastic.src.fem_benchmark import plane_strain_matrix
from ablation_study.wire_rut import wire_reference_depths

def wire(x,downward):
 keep=(x>=-1.8-1e-10)&(x<=1.8+1e-10)
 w=wire_reference_depths(x[keep],-1000*np.asarray(downward)[keep])
 return np.array([w['LLH'],w['RLH'],max(w['LLH'],w['RLH'])])

def rectangle_B(dx,dz,a,b):
 B=np.zeros((len(dx),3,8));d_x=.5*np.array([-(1-b),1-b,1+b,-(1+b)])[None,:]/dx[:,None]
 d_z=np.broadcast_to(.5*np.array([-(1-a),-(1+a),1+a,1-a])/dz,(len(dx),4))
 B[:,0,0::2]=d_x;B[:,1,1::2]=d_z;B[:,2,0::2]=d_z;B[:,2,1::2]=d_x
 return B,dx*dz/4

def solve(h=.15,b=.35,E=(3000.,200.,80.),nx_lane=72,nz_layer=6,width=7.2,depth=4.,N=1e6,T_F=100.,blocks=12,pressure=7e5,asymmetry=1.):
 if not (0<h<h+b<depth and min(E)>0 and N>=0 and T_F>0):raise ValueError('Invalid conditional material/domain/exposure')
 dx0=3.6/nx_lane
 x=np.unique(np.r_[np.arange(-width/2,width/2+dx0/2,dx0),[-1.8,1.8,-.95,-.65,.65,.95]])
 x=x[(x>=-width/2-1e-10)&(x<=width/2+1e-10)]
 x=np.array([v for i,v in enumerate(x) if i==0 or v-x[i-1]>1e-9])
 z=np.unique(np.r_[np.linspace(0,h,nz_layer+1),np.linspace(h,h+b,nz_layer+1),h+b+(depth-h-b)*np.linspace(0,1,3*nz_layer+1)**1.7])
 xx,zz=np.meshgrid(x,z);nodes=np.c_[xx.ravel(),zz.ravel()];nd=2*len(nodes);nx=len(x)-1;nz=len(z)-1
 dtype=np.int32 if nd<np.iinfo(np.int32).max else np.int64
 count=nx*nz*64;rows=np.empty(count,dtype=dtype);cols=np.empty(count,dtype=dtype);values=np.empty(count)
 dx=np.diff(x);local=np.arange(nx,dtype=dtype);gp=[-1/np.sqrt(3),1/np.sqrt(3)]
 C_layers=[plane_strain_matrix(E[k]*1e6,[.3,.35,.4][k]) for k in range(3)]
 def row_dofs(j):
  n=j*(nx+1)+local;ids=np.stack([n,n+1,n+nx+2,n+nx+1],axis=1)
  return np.stack([2*ids,2*ids+1],axis=2).reshape(nx,8)
 for j in range(nz):
  layer=0 if z[j]<h-1e-10 else 1 if z[j]<h+b-1e-10 else 2
  C=C_layers[layer];dofs=row_dofs(j);ke=np.zeros((nx,8,8));dz=z[j+1]-z[j]
  for a in gp:
   for bb in gp:
    B,det=rectangle_B(dx,dz,a,bb)
    ke+=np.einsum('nki,kl,nlj,n->nij',B,C,B,det,optimize=True)
  lo=j*nx*64;hi=(j+1)*nx*64
  rows[lo:hi]=np.broadcast_to(dofs[:,:,None],(nx,8,8)).ravel()
  cols[lo:hi]=np.broadcast_to(dofs[:,None,:],(nx,8,8)).ravel();values[lo:hi]=ke.ravel()
 K=coo_matrix((values,(rows,cols)),shape=(nd,nd)).tocsr()
 del rows,cols,values,ke,B;gc.collect()
 load=np.zeros(nd)
 for left,right,weight in [(-.95,-.65,1.),(.65,.95,asymmetry)]:
  lo=np.maximum(x[:-1],left);hi=np.minimum(x[1:],right);hi=np.maximum(hi,lo)
  force_right=((hi-x[:-1])**2-(lo-x[:-1])**2)/(2*dx);force_left=hi-lo-force_right
  load[1:2*nx:2]+=pressure*weight*force_left;load[3:2*(nx+1):2]+=pressure*weight*force_right
 bottom=np.flatnonzero(np.isclose(nodes[:,1],depth));sides=np.flatnonzero(np.isclose(abs(nodes[:,0]),width/2))
 fixed=np.unique(np.r_[2*bottom,2*bottom+1,2*sides]);free=np.setdiff1d(np.arange(nd),fixed)
 lu=splu(K[free][:,free].tocsc());elastic=np.zeros(nd);elastic[free]=lu.solve(load[free]);rhs=np.zeros(nd)
 C=C_layers[0]
 for j in range(nz):
  if z[j]>=h-1e-10:break
  dofs=row_dofs(j);fe=np.zeros((nx,8));dz=z[j+1]-z[j]
  for a in gp:
   for bb in gp:
    B,det=rectangle_B(dx,dz,a,bb);strain=np.einsum('nki,ni->nk',B,elastic[dofs])
    ep=np.zeros((nx,3));ep[:,1]=-np.maximum(0,-strain[:,1])*10**-3.35412*T_F**1.5606
    fe+=np.einsum('nki,kl,nl,n->ni',B,C,ep,det,optimize=True)
  np.add.at(rhs,dofs.ravel(),fe.ravel())
 power=0.;prior=0.
 for end in np.linspace(0,N,blocks+1)[1:]:power+=end**.4791-prior**.4791;prior=end
 f=rhs*power;u=np.zeros(nd);u[free]=lu.solve(f[free]);residual=np.linalg.norm((K@u-f)[free])/max(np.linalg.norm(f[free]),1e-30)
 return dict(x=x,nodes=nodes,u=u,elastic=elastic,K=K,f=f,free=free,scalar=wire(x,u.reshape(-1,2)[:nx+1,1]),residual=float(residual),applied_force=float(load.sum()),power=power)
