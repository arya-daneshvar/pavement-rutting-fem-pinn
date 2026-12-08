"""Conditional sequential elastic/HMA permanent-eigenstrain Q4 model.

Coordinates/displacements: x transverse, z downward; SI throughout.
Published scalar power law is adapted spatially, as specified in PROTOCOL.md.
"""
from pathlib import Path
import sys
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pde_pinn_elastic.src.fem_benchmark import q4_B, plane_strain_matrix
from ablation_study.wire_rut import wire_reference_depths

def wire(x,downward):
    keep=(x>=-1.8-1e-10)&(x<=1.8+1e-10)
    w=wire_reference_depths(x[keep],-1000*np.asarray(downward)[keep])
    return np.array([w['LLH'],w['RLH'],max(w['LLH'],w['RLH'])])

def solve(h=.15,b=.35,E=(3000.,200.,80.),nx_lane=72,nz_layer=6,width=7.2,depth=4.,N=1e6,T_F=100.,blocks=12,pressure=7e5,asymmetry=1.):
    if not (0<h<h+b<depth and min(E)>0 and N>=0 and T_F>0):
        raise ValueError('Invalid conditional material/domain/exposure')
    # Preserve lane edges and contact edges at every refinement/domain extent.
    dx=3.6/nx_lane
    x=np.unique(np.r_[np.arange(-width/2,width/2+dx/2,dx),[-1.8,1.8,-.95,-.65,.65,.95]])
    x=x[(x>=-width/2-1e-10)&(x<=width/2+1e-10)]
    # Remove floating near-duplicates before Jacobian evaluation.
    x=np.array([v for i,v in enumerate(x) if i==0 or v-x[i-1]>1e-9])
    # Domain extension preserves the existing near-field vertical mesh.
    # Refinement halves both the initial spacing and log-depth step.
    sub=.05*np.expm1(np.arange(1000,dtype=float)/nz_layer)
    sub=sub[sub<depth-h-b-1e-9]
    z=np.unique(np.r_[np.linspace(0,h,nz_layer+1),np.linspace(h,h+b,nz_layer+1),h+b+sub,depth])
    xx,zz=np.meshgrid(x,z);nodes=np.c_[xx.ravel(),zz.ravel()];nd=2*len(nodes);nx=len(x)-1
    rows=[];cols=[];values=[];quadrature=[];load=np.zeros(nd)
    gp=[-1/np.sqrt(3),1/np.sqrt(3)]
    for j in range(len(z)-1):
        layer=0 if z[j]<h-1e-10 else 1 if z[j]<h+b-1e-10 else 2
        C=plane_strain_matrix(E[layer]*1e6,[.3,.35,.4][layer])
        for i in range(nx):
            n=j*(nx+1)+i;ids=np.array([n,n+1,n+nx+2,n+nx+1]);dofs=np.c_[2*ids,2*ids+1].ravel()
            ke=np.zeros((8,8));qs=[]
            for a in gp:
                for bb in gp:
                    B,det,_=q4_B(nodes[ids],a,bb);ke+=B.T@C@B*det
                    if layer==0:qs.append((B,det))
            rr,cc=np.meshgrid(dofs,dofs,indexing='ij');rows.extend(rr.ravel());cols.extend(cc.ravel());values.extend(ke.ravel())
            if qs:quadrature.append((dofs,C,qs))
    for i in range(nx):
        a,bx=x[i:i+2]
        for lo,hi,weight in [(-.95,-.65,1.),(.65,.95,asymmetry)]:
            l=max(a,lo);r=min(bx,hi)
            if r<=l:continue
            # Linear edge shape functions integrated analytically.
            right=((r-a)**2-(l-a)**2)/(2*(bx-a));left=r-l-right
            load[2*i+1]+=pressure*weight*left;load[2*(i+1)+1]+=pressure*weight*right
    K=coo_matrix((values,(rows,cols)),shape=(nd,nd)).tocsr()
    bottom=np.flatnonzero(np.isclose(nodes[:,1],depth));sides=np.flatnonzero(np.isclose(abs(nodes[:,0]),width/2))
    fixed=np.unique(np.r_[2*bottom,2*bottom+1,2*sides]);free=np.setdiff1d(np.arange(nd),fixed)
    lu=splu(K[free][:,free].tocsc())
    elastic=np.zeros(nd);elastic[free]=lu.solve(load[free])
    # Unit cumulative-power eigenstrain RHS; tension positive strain, z down.
    rhs=np.zeros(nd)
    for dofs,C,qs in quadrature:
        fe=np.zeros(8)
        for B,det in qs:
            compressive=max(0.,-(B@elastic[dofs])[1])
            ep=np.array([0.,-compressive*10**-3.35412*T_F**1.5606,0.])
            fe+=B.T@C@ep*det
        rhs[dofs]+=fe
    # Exact power differences constitute the repetition-block integration.
    power=0.
    for end in np.linspace(0,N,blocks+1)[1:]:
        start=(power**(1/.4791)) if power>0 else 0.
        power+=end**.4791-start**.4791
    f=rhs*power;u=np.zeros(nd);u[free]=lu.solve(f[free])
    residual=np.linalg.norm((K@u-f)[free])/max(np.linalg.norm(f[free]),1e-30)
    return dict(x=x,nodes=nodes,u=u,elastic=elastic,K=K,f=f,free=free,
                scalar=wire(x,u.reshape(-1,2)[:nx+1,1]),residual=float(residual),
                applied_force=float(load.sum()),power=power)
