"""Small-strain bonded Hex8 solids; x transverse, y travel, z down (SI).

Engineering Voigt order xx, yy, zz, xy, yz, xz. Full 2^3 integration.
Half axle by x symmetry; finite y extent with transverse normal rollers.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import cg, splu, LinearOperator
import pyamg
from cvxopt import matrix as cv_matrix, spmatrix as cv_spmatrix, cholmod

class Cholesky:
    """Sparse SPD factorization using the bundled CVXOPT/CHOLMOD backend."""
    def __init__(self,A):
        a=A.tocoo()
        c=cv_spmatrix(a.data,a.row.astype(np.int64),a.col.astype(np.int64),size=A.shape)
        self.factor=cholmod.symbolic(c);cholmod.numeric(c,self.factor)
    def solve(self,b):
        out=cv_matrix(np.asarray(b,dtype=float));cholmod.solve(self.factor,out)
        return np.asarray(out).reshape(np.asarray(b).shape)

SIGNS=np.array([[x,y,z] for z in [-1,1] for y in [-1,1] for x in [-1,1]])
LENGTH=20000/(700000*.18)

def shape(q, size):
    q=np.asarray(q); size=np.atleast_2d(size)
    A=(1+SIGNS*q)/2
    N=A.prod(axis=1)
    D=np.stack([SIGNS[:,j]/2*np.prod(A[:,[k for k in range(3) if k!=j]],axis=1) for j in range(3)],axis=1)
    D=D[None,:,:]*2/size[:,None,:]
    B=np.zeros((len(size),6,24))
    B[:,0,0::3]=D[:,:,0]; B[:,1,1::3]=D[:,:,1]; B[:,2,2::3]=D[:,:,2]
    B[:,3,0::3]=D[:,:,1]; B[:,3,1::3]=D[:,:,0]
    B[:,4,1::3]=D[:,:,2]; B[:,4,2::3]=D[:,:,1]
    B[:,5,0::3]=D[:,:,2]; B[:,5,2::3]=D[:,:,0]
    return N,B

def elasticity(E,nu):
    E=np.asarray(E); nu=np.broadcast_to(nu,E.shape)
    mu=E/(2*(1+nu)); la=E*nu/((1+nu)*(1-2*nu))
    C=np.zeros(E.shape+(6,6)); C[...,:3,:3]=la[...,None,None]
    for j in range(3): C[...,j,j]+=2*mu
    for j in range(3,6): C[...,j,j]=mu
    return C

def extend(a,end,growth=1.5):
    a=list(a); step=a[-1]-a[-2]
    while a[-1]<end-1e-10:
        step*=growth; a.append(min(end,a[-1]+step))
    return np.array(a)

class Mesh:
    def __init__(self,cfg,refine=False,extent=30.):
        self.cfg=cfg; self.extent=extent
        x=extend([0,.25,.45,.60,.65,.74,.83,.90,.97,1.06,1.15,1.30,1.5,1.8],extent)
        yp=extend([0,LENGTH/2,.20,.40,.70,1.,1.4,1.8],extent)
        y=np.r_[-yp[:0:-1],yp]
        z=[0.]; layers=[]
        for i,l in enumerate(cfg['layers']):
            top=z[-1]
            if l['type']=='subgrade': zz=extend([top,top+.18,top+.40],extent)
            else: zz=np.linspace(top,top+l['thickness_m'],max(1,int(np.ceil(l['thickness_m']/(.04 if l['type']=='hma' else .16))))+1)
            z.extend(zz[1:]); layers.extend([i]*(len(zz)-1))
        z=np.array(z)
        if refine:
            # Directional checks avoid an 8x-element memory spike on this host.
            if refine in [True,'xz','xz2']:
                x=np.sort(np.r_[x,(x[:-1]+x[1:])/2])
                if refine=='xz2':
                    centers=(x[:-1]+x[1:])/2
                    x=np.sort(np.r_[x,centers[centers<1.8]])
            if refine in [True,'y']:y=np.sort(np.r_[y,(y[:-1]+y[1:])/2])
            if refine in [True,'xz','xz2']:
                z=np.sort(np.r_[z,(z[:-1]+z[1:])/2]); layers=np.repeat(layers,2)
                if refine=='xz2':
                    centers=(z[:-1]+z[1:])/2
                    select=centers<.60
                    z=np.sort(np.r_[z,centers[select]])
                    layers=np.repeat(layers,1+select)
        self.x=x; self.y=y; self.z=z
        zz,yy,xx=np.meshgrid(z,y,x,indexing='ij'); self.nodes=np.c_[xx.ravel(),yy.ravel(),zz.ravel()]
        nx=len(x); ny=len(y)
        k,j,i=np.meshgrid(np.arange(len(z)-1),np.arange(ny-1),np.arange(nx-1),indexing='ij')
        n=(k*nx*ny+j*nx+i).ravel()
        self.elements=np.stack([n+dz*nx*ny+dy*nx+dx for dz in range(2) for dy in range(2) for dx in range(2)],axis=1)
        self.dofs=(3*self.elements[:,:,None]+np.arange(3)).reshape(-1,24)
        self.size=np.c_[np.diff(x)[i.ravel()],np.diff(y)[j.ravel()],np.diff(z)[k.ravel()]]
        self.centers=self.nodes[self.elements].mean(axis=1)
        self.layer=np.asarray(layers)[k.ravel()]; self.types=np.array([l['type'] for l in cfg['layers']])[self.layer]
        self.nel=len(n); self.nd=len(self.nodes)*3
        fixed=[]
        for axis in range(3):
            mask=np.isclose(self.nodes[:,axis],extent)
            if axis==0: mask|=np.isclose(self.nodes[:,0],0)
            if axis==1: mask|=np.isclose(self.nodes[:,1],-extent)
            fixed.extend(3*np.flatnonzero(mask)+axis)
        self.fixed=np.unique(fixed); self.free=np.setdiff1d(np.arange(self.nd),self.fixed)
        gp,gw=np.polynomial.legendre.leggauss(2)
        self.q=np.array([[a,b,c] for c in gp for b in gp for a in gp])
        self.B=np.array([shape(q,self.size)[1] for q in self.q])
        self.vol=self.size.prod(axis=1); self.weight=np.broadcast_to(self.vol/8,(8,self.nel))

    def traction(self,position=0.):
        """Exact integral of constant rectangular pressure over cut surface cells."""
        f=np.zeros(self.nd); nx=len(self.x); ny=len(self.y)
        for j in range(ny-1):
            ya,yb=self.y[j:j+2]; lo=max(ya,position-LENGTH/2); hi=min(yb,position+LENGTH/2)
            if hi<=lo: continue
            iy=np.array([((yb*hi-hi**2/2)-(yb*lo-lo**2/2))/(yb-ya),((hi**2/2-ya*hi)-(lo**2/2-ya*lo))/(yb-ya)])
            for c in [.74,1.06]:
                for i in range(nx-1):
                    xa,xb=self.x[i:i+2]; a=max(xa,c-.09); b=min(xb,c+.09)
                    if b<=a:continue
                    ix=np.array([((xb*b-b*b/2)-(xb*a-a*a/2))/(xb-xa),((b*b/2-xa*b)-(a*a/2-xa*a))/(xb-xa)])
                    for dy in range(2):
                        for dx in range(2): f[3*((j+dy)*nx+i+dx)+2]+=700000*ix[dx]*iy[dy]
        return f

    def swept_traction(self,order=3):
        """Exact passage integral for the piecewise-quadratic consistent load.

        Breakpoints occur when either tire edge crosses a surface element edge.
        Two Gauss points suffice; three are used as the default/replay check.
        """
        edges=np.r_[self.y-LENGTH/2,self.y+LENGTH/2]
        edges=np.unique(np.r_[-1.5,edges[(edges>-1.5)&(edges<1.5)],1.5])
        q,w=np.polynomial.legendre.leggauss(order);f=np.zeros(self.nd)
        for a,b in zip(edges[:-1],edges[1:]):
            for t,v in zip((a+b)/2+(b-a)/2*q,w):f+=self.traction(t)*(b-a)/2*v/LENGTH
        return f

    def operator(self,surface_temp=21.1,gradient=True,homogeneous=None,reference=None,direct=False):
        z=self.centers[:,2]
        T=21.1+(surface_temp-21.1)*np.exp(-z/.15) if gradient else np.full(self.nel,surface_temp)
        E=np.exp(np.interp(T,self.cfg['E_temperatures_c'],np.log(self.cfg['E_hma_pa'])))
        nu=np.full(self.nel,.35)
        for typ in ['aggregate','subgrade']:
            mask=self.types==typ; E[mask]=self.cfg['unbound'][typ]['E_pa']
            if typ=='subgrade':nu[mask]=.40
        if homogeneous is not None: E[:]=homogeneous[0]; nu[:]=homogeneous[1]
        return Operator(self,elasticity(E,nu),T,reference=reference,direct=direct)

    def query(self,u,points):
        p=np.asarray(points); a=[]; ij=[]
        for d,v in enumerate([self.x,self.y,self.z]):
            ii=np.clip(np.searchsorted(v,p[:,d],side='right')-1,0,len(v)-2)
            ij.append(ii); a.append(2*(p[:,d]-v[ii])/(v[ii+1]-v[ii])-1)
        ids=(ij[2]*(len(self.y)-1)+ij[1])*(len(self.x)-1)+ij[0]
        q=np.array(a).T; N=np.prod((1+q[:,None,:]*SIGNS[None,:,:])/2,axis=2)
        return np.einsum('pi,pij->pj',N,u[self.dofs[ids]].reshape(-1,8,3))

    def query_strain(self,u,points):
        p=np.asarray(points); ii=[];qq=[]
        for d,v in enumerate([self.x,self.y,self.z]):
            ids=np.clip(np.searchsorted(v,p[:,d],side='right')-1,0,len(v)-2)
            ii.append(ids);qq.append(2*(p[:,d]-v[ids])/(v[ids+1]-v[ids])-1)
        ids=(ii[2]*(len(self.y)-1)+ii[1])*(len(self.x)-1)+ii[0]
        q=np.array(qq).T;A=(1+q[:,None,:]*SIGNS[None,:,:])/2
        D=np.stack([SIGNS[None,:,j]/2*np.prod(A[:,:,[k for k in range(3) if k!=j]],axis=2) for j in range(3)],axis=2)*2/self.size[ids,None,:]
        du=np.einsum('pij,pik->pkj',D,u[self.dofs[ids]].reshape(-1,8,3))
        return np.c_[du[:,0,0],du[:,1,1],du[:,2,2],du[:,0,1]+du[:,1,0],du[:,1,2]+du[:,2,1],du[:,0,2]+du[:,2,0]],ids

class Operator:
    def __init__(self,m,C,T,reference=None,direct=False):
        self.m=m; self.C=C; self.T=T
        ke=np.zeros((m.nel,24,24))
        for B,w in zip(m.B,m.weight):ke+=np.einsum('eia,eij,ejb,e->eab',B,C,B,w,optimize=True)
        rows=np.broadcast_to(m.dofs[:,:,None],ke.shape).ravel(); cols=np.broadcast_to(m.dofs[:,None,:],ke.shape).ravel()
        self.K=coo_matrix((ke.ravel(),(rows,cols)),shape=(m.nd,m.nd)).tocsr()
        self.Kf=self.K[m.free][:,m.free]
        self.scale=1/np.sqrt(self.Kf.diagonal()); D=diags(self.scale)
        self.A=(D@self.Kf@D).tocsr()
        self.lu=None
        if direct:
            self.lu=Cholesky(self.A)
            return
        if reference is not None and reference.lu is not None:
            ratio=reference.scale/self.scale
            self.M=LinearOperator(self.A.shape,matvec=lambda v:ratio*reference.lu.solve(ratio*v))
            return
        # Rigid body near-nullspace modes, restricted to free unknowns.
        n=m.nodes; modes=np.zeros((m.nd,6))
        for d in range(3):modes[d::3,d]=1
        modes[1::3,3]=-n[:,2];modes[2::3,3]=n[:,1]
        modes[0::3,4]=n[:,2];modes[2::3,4]=-n[:,0]
        modes[0::3,5]=-n[:,1];modes[1::3,5]=n[:,0]
        self.amg=pyamg.smoothed_aggregation_solver(self.A,B=modes[m.free]/self.scale[:,None],symmetry='symmetric',max_coarse=100,smooth=('energy',{'degree':2}),presmoother=('gauss_seidel',{'sweep':'symmetric','iterations':2}),postsmoother=('gauss_seidel',{'sweep':'symmetric','iterations':2}))
        self.M=self.amg.aspreconditioner(cycle='V')

    def solve(self,f):
        m=self.m; rhs=self.scale*f[m.free]; count=[0]
        def callback(_):count[0]+=1
        if self.lu is not None:v=self.lu.solve(rhs);info=0
        else:v,info=cg(self.A,rhs,M=self.M,rtol=2e-9,atol=0,maxiter=3000,callback=callback)
        if info:raise ArithmeticError(f'CG failed: {info}')
        u=np.zeros(m.nd);u[m.free]=self.scale*v
        strain=np.einsum('qeia,ea->qei',m.B,u[m.dofs],optimize=True)
        r=self.K@u-f; residual=np.linalg.norm(r[m.free])/max(np.linalg.norm(f[m.free]),1e-30)
        energy=np.einsum('qei,eij,qej,qe->',strain,self.C,strain,m.weight,optimize=True)
        work=u@f; check=dict(equilibrium=float(residual),work_energy=float(abs(energy-work)/max(abs(work),1e-30)),iterations=count[0])
        if max(check['equilibrium'],check['work_energy'])>2e-7:raise ArithmeticError(str(check))
        return u,strain,check

    def eigen_force(self,ep):
        m=self.m;fe=np.einsum('qeia,eij,qej,qe->ea',m.B,self.C,ep,m.weight,optimize=True)
        f=np.zeros(m.nd);np.add.at(f,m.dofs.ravel(),fe.ravel());return f

def flow(stress,Eref,compaction=.20):
    """Dissipative stress-proportional tensor surrogate, NOT identified plasticity.

    eps_p normal = 1.5*s/Eref - compaction*p/(3 Eref).
    Engineering shear = 3*tau/Eref. Stress:flow >= 0 pointwise.
    Volumetric flow changes sign in hydrostatic tension (dilatation).
    No yield surface, hardening, damage, or geostatic confinement is implied.
    """
    p=-stress[...,:3].mean(axis=-1); dev=stress.copy();dev[...,:3]+=p[...,None]
    ep=1.5*dev/Eref[None,:,None];ep[...,3:]*=2
    ep[...,:3]-=compaction*p[...,None]/(3*Eref[None,:,None])
    return ep

def tensor_norm(ep):
    return np.sqrt((ep[...,:3]**2).sum(axis=-1)+.5*(ep[...,3:]**2).sum(axis=-1))

def self_checks():
    size=np.array([[.7,.9,.4]]); origin=np.array([.2,-.3,.1]); nodes=origin+(SIGNS+1)/2*size
    A=np.array([[.01,.02,-.03],[.04,-.01,.02],[-.02,.05,.03]])
    u=(nodes@A.T+np.array([2.,-3.,4.])).ravel()
    exact=np.r_[np.diag(A),A[0,1]+A[1,0],A[1,2]+A[2,1],A[0,2]+A[2,0]]
    N,B=shape([.13,-.24,.31],size)
    C=elasticity(np.array([1e9]),.35)
    rng=np.random.default_rng(534);stress=rng.normal(size=(8,1,6))*1e5;ep=flow(stress,np.array([1e9]))
    return dict(partition_error=float(abs(N.sum()-1)),affine_patch_error=float(abs(B[0]@u-exact).max()),minimum_dissipation=float(np.min(np.sum(stress*ep,axis=-1))),C_min_eigenvalue=float(np.linalg.eigvalsh(C[0]).min()))
