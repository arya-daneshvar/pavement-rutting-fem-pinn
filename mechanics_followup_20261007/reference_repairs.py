"""Isolated corrections; historical solver and results remain byte-preserved."""
import numpy as np
from pde_pinn_elastic.src.fem_benchmark import q4_B as old_q4_B
from pde_pinn_elastic.interface_research.src.collocation import generate as old_generate

def q4_B(coordinates,xi,eta):
    dnat=.25*np.array([[-(1-eta),-(1-xi)],[1-eta,-(1+xi)],[1+eta,1+xi],[-(1+eta),1-xi]])
    J=dnat.T@coordinates; det=float(np.linalg.det(J))
    if det<=0:raise ValueError('non-positive Jacobian')
    deriv=dnat@np.linalg.inv(J).T
    B=np.zeros((3,8))
    for i,(dx,dz) in enumerate(deriv):
        B[0,2*i]=dx; B[1,2*i+1]=dz; B[2,2*i]=dz; B[2,2*i+1]=dx
    N=.25*np.array([(1-xi)*(1-eta),(1+xi)*(1-eta),(1+xi)*(1+eta),(1-xi)*(1+eta)])
    return B,det,N

def generate(config,seed,validation=False):
    pts=old_generate(config,seed,validation=validation)
    zi=config['geometry']['interface_depth_m']/config['scales']['length_m']
    for name in ('force_left','force_right'):
        a=getattr(pts,name); z=np.sort(np.unique(np.r_[a[:,1],zi]))
        setattr(pts,name,np.column_stack([np.full(len(z),a[0,0]),z]))
    return pts
