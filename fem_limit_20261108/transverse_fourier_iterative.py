"""Q9 cross-section / Fourier-longitudinal 3D elastic operator.

SI units. Native shoulder x, road-longitudinal y, downward-positive z.
This is a new conditional numerical model, not a qualified field teacher.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import sys
import numpy as np
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import spilu,gmres,LinearOperator
from quadratic_axisym_split import shape

THICK=np.array([.05334,.03810,.02540,.06350,.08382,.11684])
BOUNDS=np.r_[0,np.cumsum(THICK)]
NU=np.array([.35,.35,.35,.35,.35,.30,.35])

def constitutive(E,nu=NU):
    E=np.asarray(E);nu=np.asarray(nu)
    G=E/(2*(1+nu));lam=E*nu/((1+nu)*(1-2*nu))
    C=np.zeros((*E.shape,6,6));C[...,:3,:3]=lam[...,None,None]
    for i in range(3):C[...,i,i]+=2*G
    for i in range(3,6):C[...,i,i]=G
    return C

def strain_matrix(coords,q,k):
    N,dn=shape(q);J=np.einsum('ia,eib->eab',dn,coords);det=np.linalg.det(J)
    if (det<=0).any():raise ValueError('Nonpositive cross-section Jacobian')
    grad=np.einsum('ia,eba->eib',dn,np.linalg.inv(J))
    B=np.zeros((len(coords),6,27),complex)
    for i in range(9):
        dx,dz=grad[:,i].T
        B[:,0,3*i]=dx
        B[:,1,3*i+1]=1j*k*N[i]
        B[:,2,3*i+2]=dz
        B[:,3,3*i]=1j*k*N[i];B[:,3,3*i+1]=dx
        B[:,4,3*i+1]=dz;B[:,4,3*i+2]=1j*k*N[i]
        B[:,5,3*i]=dz;B[:,5,3*i+2]=dx
    return B,det,N

def graded_side(start,end,h):
    values=[start]
    direction=1 if end>start else -1
    while abs(values[-1]-end)>1e-10:
        h*=1.35;values.append(values[-1]+direction*min(h,abs(end-values[-1])))
    return np.array(values)

class Model:
    def __init__(self,level=0,width=12.,depth=8.,k=0.):
        self.k=float(k);self.level=level;self.width=width;self.depth=depth
        core=np.linspace(-.5,4.,int(np.ceil(4.5/(.16/2**level)))+1)
        midpoint=1.75
        xc=np.unique(np.r_[core,graded_side(core[0],midpoint-width/2,.16/2**level),graded_side(core[-1],midpoint+width/2,.16/2**level)])
        zc=[0.]
        for a,b in zip(BOUNDS[:-1],BOUNDS[1:]):zc.extend(np.linspace(a,b,3*2**level+1)[1:])
        h=.04/2**level
        while zc[-1]<depth-1e-10:
            zc.append(min(depth,zc[-1]+h));h*=1+.12/2**level if zc[-1]<2. else 1.2
        self.xc=xc;self.zc=np.asarray(zc)
        self.x=np.sort(np.r_[xc,(xc[:-1]+xc[1:])/2]);self.z=np.sort(np.r_[self.zc,(self.zc[:-1]+self.zc[1:])/2])
        xx,zz=np.meshgrid(self.x,self.z);self.nodes=np.c_[xx.ravel(),zz.ravel()]
        nx=len(xc)-1;nz=len(self.zc)-1;stride=len(self.x)
        j,i=np.meshgrid(np.arange(nz),np.arange(nx),indexing='ij');n=(2*j*stride+2*i).ravel()
        self.e=np.stack([n+dz*stride+dx for dz in range(3) for dx in range(3)],axis=1)
        self.layer=np.repeat(np.minimum(np.searchsorted(BOUNDS[1:],(self.zc[:-1]+self.zc[1:])/2),6),nx)
        self.dofs=(3*self.e[:,:,None]+np.arange(3)).reshape(-1,27);self.nd=3*len(self.nodes)
        bottom=np.arange(len(self.nodes)-stride,len(self.nodes));left=np.arange(0,len(self.nodes),stride);right=left+stride-1
        self.fixed=np.unique(np.r_[(3*bottom[:,None]+np.arange(3)).ravel(),3*left,3*right]);self.free=np.setdiff1d(np.arange(self.nd),self.fixed)
        gp,gw=np.polynomial.legendre.leggauss(3);self.quadrature=[(a,b,wa*wb) for a,wa in zip(gp,gw) for b,wb in zip(gp,gw)]

    def load(self,centers=(.8,2.5),halfwidth=.15,line_force_N_per_m=80000/152.4):
        # Smooth pressure strips are an explicit passage-averaged scenario,
        # not measured tire footprints or timestamped individual traffic.
        force=np.zeros(self.nd,complex);gp,gw=np.polynomial.legendre.leggauss(16)
        for i,(a,b) in enumerate(zip(self.xc[:-1],self.xc[1:])):
            cuts=sorted(set([a,b]+[v for c in centers for v in [c-halfwidth,c+halfwidth] if a<v<b]))
            for lo,hi in zip(cuts[:-1],cuts[1:]):
                for q,w in zip(gp,gw):
                    x=(lo+hi)/2+(hi-lo)*q/2;xi=2*(x-a)/(b-a)-1
                    N,_=shape([xi,-1])
                    pressure=sum(.5*(line_force_N_per_m/len(centers)/halfwidth)*(1+np.cos(np.pi*(x-c)/halfwidth)) if abs(x-c)<halfwidth else 0. for c in centers)
                    force[self.dofs[i][2::3]]+=N*pressure*(hi-lo)/2*w
        assert abs(force.sum().real-line_force_N_per_m)<1e-7
        return force

    def operator(self,C):
        C=np.asarray(C);K=None
        for lo in range(0,len(self.e),250):
            sl=slice(lo,min(lo+250,len(self.e)));coords=self.nodes[self.e[sl]];ke=np.zeros((len(coords),27,27),complex)
            for a,b,w in self.quadrature:
                B,det,_=strain_matrix(coords,[a,b],self.k)
                ke+=np.einsum('eia,eij,ejb,e->eab',B.conj(),C[self.layer[sl]],B,det*w,optimize=True)
            phase=np.tile(np.array([1.,1j,1.]),9)
            ke=phase.conj()[None,:,None]*ke*phase[None,None,:]
            if np.max(abs(ke.imag))>1e-10*max(np.max(abs(ke.real)),1.):raise ValueError('Modal phase transform is not real')
            ke=ke.real.copy()
            d=self.dofs[sl];rows=np.broadcast_to(d[:,:,None],ke.shape);cols=np.broadcast_to(d[:,None,:],ke.shape)
            part=coo_matrix((ke.ravel(),(rows.ravel(),cols.ravel())),shape=(self.nd,self.nd)).tocsc();part.eliminate_zeros();K=part if K is None else K+part
        K.eliminate_zeros()
        free=K[self.free][:,self.free];scale=1/np.sqrt(free.diagonal().real);D=diags(scale)
        A=(D@free@D).tocsc()
        ilu=spilu(A,drop_tol=1e-4,fill_factor=6,permc_spec='COLAMD')
        pre=LinearOperator(A.shape,matvec=ilu.solve,dtype=float)
        class Iterative:
            def solve(self,b):
                if not np.any(b):return np.zeros_like(b)
                x,info=gmres(A,b,M=pre,rtol=1e-12,atol=0.,restart=60,maxiter=100)
                if info:raise RuntimeError(f'GMRES did not converge: {info}')
                return x
        lu=Iterative()
        return dict(K=K,lu=lu,scale=scale,C=C,phase=np.tile(np.array([1.,1j,1.]),len(self.nodes)))

    def gp_fields(self,u):
        strain=[];coords=[];weights=[]
        for a,b,w in self.quadrature:
            B,det,N=strain_matrix(self.nodes[self.e],[a,b],self.k)
            strain.append(np.einsum('eia,ea->ei',B,u[self.dofs],optimize=True))
            coords.append(np.einsum('i,eij->ej',N,self.nodes[self.e]));weights.append(det*w)
        return np.stack(strain,axis=1),np.stack(coords,axis=1),np.stack(weights,axis=1)

    def rhs(self,C,p):
        out=np.zeros(self.nd,complex)
        for q,(a,b,w) in enumerate(self.quadrature):
            B,det,_=strain_matrix(self.nodes[self.e],[a,b],self.k)
            stress=np.einsum('eij,ej->ei',C[self.layer],p[:,q],optimize=True)
            local=np.einsum('eia,ei,e->ea',B.conj(),stress,det*w,optimize=True)
            out+=np.bincount(self.dofs.ravel(),weights=local.real.ravel(),minlength=self.nd)+1j*np.bincount(self.dofs.ravel(),weights=local.imag.ravel(),minlength=self.nd)
        return out

    def solve(self,op,force,p=None):
        C=op['C'];K=op['K'];phase=op['phase']
        def action(v):return phase*(K@(phase.conj()*v))
        def linear_solve(v):
            transformed=phase[self.free].conj()*v
            return phase[self.free]*scale*(op['lu'].solve(scale*transformed.real)+1j*op['lu'].solve(scale*transformed.imag))
        if p is None:p=np.zeros((len(self.e),9,6),complex)
        rhs=force+self.rhs(C,p);u=np.zeros(self.nd,complex);scale=op['scale']
        u[self.free]=linear_solve(rhs[self.free])
        for _ in range(3):
            r=rhs-action(u)
            if np.linalg.norm(r[self.free])/max(np.linalg.norm(rhs[self.free]),1.)<1e-10:break
            u[self.free]+=linear_solve(r[self.free])
        eps,coords,w=self.gp_fields(u);stress=np.einsum('eij,eqj->eqi',C[self.layer],eps-p,optimize=True)
        r=action(u)-rhs;norm=max(np.linalg.norm(rhs[self.free]),1.)
        energy=.5*np.real(np.vdot(u,action(u)));qenergy=.5*np.real(np.einsum('eqi,eij,eqj,eq->',eps.conj(),C[self.layer],eps,w,optimize=True))
        modal_y_term=-1j*self.k*np.sum(stress[:,:,4]*w)
        fixed_z=self.fixed[self.fixed%3==2]
        balance=abs(r[fixed_z].sum()+force[2::3].sum()-modal_y_term)/max(np.linalg.norm(force),np.linalg.norm(rhs),1.)
        checks=dict(free_equilibrium=float(np.linalg.norm(r[self.free])/norm),energy=float(abs(energy-qenergy)/max(abs(qenergy),1e-20)),modal_vertical_balance=float(balance),hermitian_energy_imaginary=float(abs(np.imag(np.vdot(u,action(u))))/max(abs(2*energy),1e-20)))
        return dict(u=u,strain=eps,stress=stress,p=p,coords=coords,weights=w,checks=checks)

    def surface(self,u,x):
        result=[]
        for value in np.asarray(x):
            i=np.clip(np.searchsorted(self.xc,value,side='right')-1,0,len(self.xc)-2)
            xi=2*(value-self.xc[i])/(self.xc[i+1]-self.xc[i])-1;N,_=shape([xi,-1])
            result.append(N@u[self.dofs[i][2::3]])
        return np.asarray(result)

    def fields(self,result,points,C,p_at_points=None):
        points=np.asarray(points);fields=[]
        for x,z in points:
            ix=np.clip(np.searchsorted(self.xc,x,side='right')-1,0,len(self.xc)-2);iz=np.clip(np.searchsorted(self.zc,z,side='right')-1,0,len(self.zc)-2)
            e=iz*(len(self.xc)-1)+ix
            q=[2*(x-self.xc[ix])/(self.xc[ix+1]-self.xc[ix])-1,2*(z-self.zc[iz])/(self.zc[iz+1]-self.zc[iz])-1]
            B,_,N=strain_matrix(self.nodes[self.e[e]][None],q,self.k);uv=result['u'][self.dofs[e]];eps=B[0]@uv
            permanent=np.zeros(6,complex) if p_at_points is None else np.asarray(p_at_points(x,z,self.layer[e]),complex)
            fields.append(np.r_[N@uv.reshape(9,3),eps,C[self.layer[e]]@(eps-permanent)])
        return np.asarray(fields)

def patch_test():
    xx,zz=np.meshgrid([.1,.5,.9],[.2,.4,.6]);coords=np.c_[xx.ravel(),zz.ravel()]
    A=np.array([[.01,.02],[.03,.04],[.05,.06]]);b=np.array([.007,.008,.009]);uv=coords@A.T+b
    k=.17;q=[.27,-.31];B,_,N=strain_matrix(coords[None],q,k);v=N@uv
    expected=np.array([A[0,0],1j*k*v[1],A[2,1],1j*k*v[0]+A[1,0],A[1,1]+1j*k*v[2],A[0,1]+A[2,0]])
    error=float(abs(B[0]@uv.ravel()-expected).max())
    return dict(modal_affine_strain_error=error,passed=error<1e-12)
