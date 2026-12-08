"""Vectorized axisymmetric Q4 elasticity; SI units and downward-positive z.

Fresh isolated implementation. The historical axisymmetric solver is read-only.
K(E) is assembled from seven unit-modulus layer matrices for bounded inversions.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / '02 - First test'))
from src.fem.axisymmetric import ElasticLayer, make_axisymmetric_mesh, _surface_load_vector

THICK = np.array([.05334,.03810,.02540,.06350,.08382,.11684])
NU = np.array([.35,.35,.35,.35,.35,.30,.35])
BOUNDS = np.r_[0, np.cumsum(THICK)]
SIGNS = np.array([[-1,-1],[1,-1],[1,1],[-1,1]])

def shape(q):
    factors = 1 + SIGNS * np.asarray(q)
    N = factors.prod(1) / 4
    dn = np.column_stack([SIGNS[:,0]*factors[:,1], SIGNS[:,1]*factors[:,0]]) / 4
    return N, dn

def B_matrix(coords, q):
    N, dn = shape(q)
    J = np.einsum('ia,eib->eab', dn, coords)
    det = np.linalg.det(J)
    if np.any(det <= 0): raise ValueError('Nonpositive Jacobian')
    # J rows are natural-coordinate derivatives, columns physical coordinates.
    der = np.einsum('ia,eba->eib', dn, np.linalg.inv(J))
    r = np.einsum('i,ei->e', N, coords[:,:,0])
    if np.any(r <= 0): raise ValueError('Nonpositive quadrature radius')
    B = np.zeros((len(coords),4,8))
    for i in range(4):
        B[:,0,2*i] = der[:,i,0]
        B[:,1,2*i+1] = der[:,i,1]
        B[:,2,2*i] = N[i]/r
        B[:,3,2*i] = der[:,i,1]
        B[:,3,2*i+1] = der[:,i,0]
    return B, det, r, N

def C_matrix(E, nu=NU):
    E=np.asarray(E);nu=np.asarray(nu)
    G=E/(2*(1+nu));lam=E*nu/((1+nu)*(1-2*nu))
    C=np.zeros((*E.shape,4,4));C[...,:3,:3]=lam[...,None,None]
    for k in range(3): C[...,k,k] += 2*G
    C[...,3,3]=G
    return C

def subdivisions(end, size, growth, fine_end=.6):
    v=[0.];step=size
    while v[-1] < end-1e-10:
        if v[-1]>=fine_end-1e-10: step*=growth
        v.append(min(end,v[-1]+step))
    return np.array(v)

class Model:
    def __init__(self, level=0, extent=32., homogeneous=False):
        counts=np.array([2,2,2,2,2,4])*2**level
        # Preserve a common 0.381--2 m near-field z grid for domain extension.
        h=.04/2**level; deep=[.381];step=h
        while deep[-1]<extent-1e-10:
            deep.append(min(extent,deep[-1]+step))
            if deep[-1]>=2.:step*=1.12
        z=[0.]
        for a,b,n in zip(BOUNDS[:-1],BOUNDS[1:],counts):z.extend(np.linspace(a,b,n+1)[1:])
        z=np.r_[z,np.array(deep[1:])]
        r=subdivisions(extent,.03/2**level,1.15)
        # Fixed FWD radii, load contact, and local-neighborhood boundaries.
        required=np.array([.15,.203,.305,.457,.610,.914,1.219,1.524,2.,4.,8.,16.,32.])
        r=np.unique(np.round(np.r_[r,required[required<extent]],12))
        rr,zz=np.meshgrid(r,z);self.nodes=np.c_[rr.ravel(),zz.ravel()]
        self.r=r;self.z=z;self.extent=extent;self.level=level;nr=len(r)-1;nz=len(z)-1
        k,j=np.meshgrid(np.arange(nz),np.arange(nr),indexing='ij');n=(k*(nr+1)+j).ravel()
        self.e=np.stack([n,n+1,n+nr+2,n+nr+1],axis=1)
        self.layer=np.repeat(np.minimum(np.searchsorted(BOUNDS[1:],(z[:-1]+z[1:])/2),6),nr)
        self.dofs=(2*self.e[:,:,None]+np.arange(2)).reshape(-1,8);self.nd=2*len(self.nodes)
        top=np.arange(nr+1);axis=np.arange(0,len(self.nodes),nr+1);far=axis+nr;bottom=np.arange(nz*(nr+1),(nz+1)*(nr+1))
        self.fixed=np.unique(np.r_[2*axis,2*far,2*bottom+1]);self.free=np.setdiff1d(np.arange(self.nd),self.fixed)
        self.force=np.zeros(self.nd)
        for i,(a,b) in enumerate(zip(r[:-1],r[1:])):
            hi=min(.15,b)
            if hi<=a:continue
            for q in [-1/np.sqrt(3),1/np.sqrt(3)]:
                x=a+(q+1)*(hi-a)/2;t=(x-a)/(b-a);w=600e3*2*np.pi*x*(hi-a)/2
                self.force[2*i+1]+=(1-t)*w;self.force[2*(i+1)+1]+=t*w
        self.B=[];self.weights=[];self.qcoords=[];unit=C_matrix(np.ones(7),NU)
        if homogeneous:unit=C_matrix(np.ones(7),np.full(7,.35))
        ke=np.zeros((len(self.e),8,8));coords=self.nodes[self.e]
        for q in np.array(np.meshgrid(*[[-1/np.sqrt(3),1/np.sqrt(3)]]*2)).reshape(2,-1).T:
            B,det,rad,N=B_matrix(coords,q);w=2*np.pi*rad*det
            self.B.append(B);self.weights.append(w);self.qcoords.append(np.einsum('i,eij->ej',N,coords))
            ke+=np.einsum('eia,eij,ejb,e->eab',B,unit[self.layer],B,w,optimize=True)
        self.B=np.stack(self.B,axis=1);self.weights=np.stack(self.weights,axis=1);self.qcoords=np.stack(self.qcoords,axis=1)
        self.Kparts=[]
        for layer in range(7):
            use=self.layer==layer;d=self.dofs[use];val=ke[use]
            rows=np.broadcast_to(d[:,:,None],val.shape).ravel();cols=np.broadcast_to(d[:,None,:],val.shape).ravel()
            self.Kparts.append(coo_matrix((val.ravel(),(rows,cols)),shape=(self.nd,self.nd)).tocsc())
        self.Kfree=[K[self.free][:,self.free] for K in self.Kparts]
        self.homogeneous=homogeneous

    def solve(self,E):
        E=np.asarray(E,float)*1e6
        K=sum(x*k for x,k in zip(E,self.Kparts));Kf=sum(x*k for x,k in zip(E,self.Kfree))
        lu=splu(Kf,permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=0.,options={'SymmetricMode':True})
        u=np.zeros(self.nd);u[self.free]=lu.solve(self.force[self.free]);res=K@u-self.force
        strain=np.einsum('eqia,ea->eqi',self.B,u[self.dofs],optimize=True)
        stress=np.einsum('eij,eqj->eqi',C_matrix(E, np.full(7,.35) if self.homogeneous else NU)[self.layer],strain)
        energy=.5*float(u@(K@u));qenergy=.5*float(np.einsum('eqi,eqi,eq->',strain,stress,self.weights))
        checks={'free_equilibrium':float(np.linalg.norm(res[self.free])/np.linalg.norm(self.force[self.free])),
                'vertical_reaction':float(abs(res[self.fixed[self.fixed%2==1]].sum()+self.force.sum())/self.force.sum()),
                'energy':abs(energy-qenergy)/energy,'external_work':abs(energy-.5*u@self.force)/energy,
                'load_relative':float(abs(self.force.sum()-600e3*np.pi*.15**2)/(600e3*np.pi*.15**2))}
        return {'u':u,'strain':strain,'stress':stress,'checks':checks,'energy_J':energy,'E_MPa':E/1e6}

    def surface(self,result,r):return np.interp(r,self.r,result['u'][1:2*len(self.r):2])*1e6

    def fields(self,result,pts):
        pts=np.asarray(pts);ir=np.clip(np.searchsorted(self.r,pts[:,0],side='right')-1,0,len(self.r)-2)
        iz=np.clip(np.searchsorted(self.z,pts[:,1],side='right')-1,0,len(self.z)-2)
        idx=iz*(len(self.r)-1)+ir;dr=self.r[ir+1]-self.r[ir];dz=self.z[iz+1]-self.z[iz]
        x=(pts[:,0]-self.r[ir])/dr;y=(pts[:,1]-self.z[iz])/dz
        N=np.stack([(1-x)*(1-y),x*(1-y),x*y,(1-x)*y],axis=1)
        dR=np.stack([-(1-y),1-y,y,-y],axis=1)/dr[:,None]
        dZ=np.stack([-(1-x),-x,x,1-x],axis=1)/dz[:,None]
        uv=result['u'].reshape(-1,2)[self.e[idx]];disp=np.einsum('qi,qij->qj',N,uv)
        eps=np.stack([np.sum(dR*uv[:,:,0],axis=1),np.sum(dZ*uv[:,:,1],axis=1),disp[:,0]/pts[:,0],np.sum(dZ*uv[:,:,0]+dR*uv[:,:,1],axis=1)],axis=1)
        layer=np.minimum(np.searchsorted(BOUNDS[1:],pts[:,1]),6)
        stress=np.einsum('qij,qj->qi',C_matrix(np.asarray(result['E_MPa'])*1e6,np.full(7,.35) if self.homogeneous else NU)[layer],eps)
        return disp,eps,stress

def sample_points():
    r=np.unique(np.r_[np.linspace(.002,.148,16),np.linspace(.152,.6,24),np.linspace(.61,2,20),np.linspace(2.1,4,10)])
    zz=[];ll=[];bounds=np.r_[BOUNDS,4.]
    for l,(a,b) in enumerate(zip(bounds[:-1],bounds[1:])):
        zz.extend(a+(np.arange(12)+.37)/12*(b-a));ll.extend([l]*12)
    rr,z=np.meshgrid(r,zz);pts=np.c_[rr.ravel(),z.ravel()]
    # Deterministic quadrature-like common physical volume weights, not nodal counts.
    redges=np.r_[0,(r[:-1]+r[1:])/2,4.];rw=np.pi*np.diff(redges**2)
    weights=np.concatenate([np.tile(rw,12)*(b-a)/12 for a,b in zip(bounds[:-1],bounds[1:])])
    return pts,weights,np.repeat(ll,len(r))

def compare(m1,s1,m2,s2):
    radii=np.array([0,.075,.15,.203,.305,.457,.610,.914,1.219,1.524])
    a=m1.surface(s1,radii);b=m2.surface(s2,radii)
    rows=[{'quantity':'surface','region':'sensors_and_contact','relative_L2':float(np.linalg.norm(a-b)/np.linalg.norm(b))}]
    pts,w,layers=sample_points();a=m1.fields(s1,pts);b=m2.fields(s2,pts)
    regions={'all_common_nearfield':np.ones(len(pts),bool),'contact_nearfield':(pts[:,0]<.3)&(pts[:,1]<.5)}
    for l in range(7):regions[f'layer_{7-l}']=layers==l
    for depth in BOUNDS[1:]:regions[f'interface_{depth:.5f}']=(abs(pts[:,1]-depth)<.025)&(pts[:,0]<.6)
    for name,mask in regions.items():
        if not mask.any():continue
        for k,q in enumerate(['displacement','strain','stress']):
            norm=lambda v:np.sqrt(np.sum(w[mask,None]*v[mask]**2))
            rows.append({'quantity':q,'region':name,'relative_L2':float(norm(a[k]-b[k])/max(norm(b[k]),1e-30))})
    return rows

def patch_test():
    coords=np.array([[1.,0.],[2.,.1],[2.2,.9],[1.1,1.]])
    q=np.array([.21,-.33]);B,_,r,N=B_matrix(coords[None],q)
    # u_r = a*r and u_z = b*z+c: constant rr,zz,tt strain.
    uv=np.c_[.03*coords[:,0],-.02*coords[:,1]+.01].ravel()
    err=float(abs(B[0]@uv-np.array([.03,-.02,.03,0])).max())
    h=1e-6;dn_num=np.column_stack([(shape(q+np.eye(2)[i]*h)[0]-shape(q-np.eye(2)[i]*h)[0])/(2*h) for i in range(2)])
    derror=float(abs(dn_num-shape(q)[1]).max())
    translation=float(abs(B[0]@np.tile([0,.17],4)).max())
    return {'skew_affine_error':err,'shape_derivative_error':derror,'vertical_rigid_translation_error':translation,'pass':max(err,derror,translation)<1e-10}
