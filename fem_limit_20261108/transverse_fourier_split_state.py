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
from scipy.sparse.linalg import splu,cg,LinearOperator
from quadratic_axisym_split import shape

def two_sum(a,b):
    value=a+b;z=value-a
    return value,(a-(value-z))+(b-z)

class BlockSolver:
    """Module-level class: no dynamic class/MRO closure retaining factor arrays."""
    def __init__(self,A,groups):
        self.A=A;self.groups=groups
        self.factors=[splu(A[g][:,g].tocsc(),permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=0.,options={'SymmetricMode':True}) for g in groups]
    def precondition(self,v):
        result=np.empty_like(v)
        for g,factor in zip(self.groups,self.factors):result[g]=factor.solve(v[g])
        return result
    def solve(self,b):
        if not np.any(b):return np.zeros_like(b)
        pre=LinearOperator(self.A.shape,matvec=self.precondition,dtype=float)
        x,info=cg(self.A,b,M=pre,rtol=1e-12,atol=0.,maxiter=1000)
        if info:raise RuntimeError(f'Block-preconditioned CG did not converge: {info}')
        return x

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
    N,dn=shape(q)
    hx=coords[:,2,0]-coords[:,0,0];hz=coords[:,6,1]-coords[:,0,1]
    if np.any(hx<=0) or np.any(hz<=0):raise ValueError('Nonpositive rectangular element')
    # Model meshes are affine, axis-aligned rectangles. Avoid cancellation in
    # geometry derivatives and repeated tiny matrix inversions.
    gx=np.array([0.,.5,1.,0.,.5,1.,0.,.5,1.]);gz=np.array([0.,0.,0.,.5,.5,.5,1.,1.,1.])
    expected=np.stack([coords[:,0,0,None]+hx[:,None]*gx,coords[:,0,1,None]+hz[:,None]*gz],axis=2)
    if not np.allclose(coords,expected,rtol=1e-12,atol=1e-13):raise ValueError('Nonrectangular geometry requires a general Jacobian kernel')
    det=hx*hz/4
    grad=dn[None,:,:]*np.stack([2/hx,2/hz],axis=1)[:,None,:]
    # Enforce exact derivative partition at the element centre.
    grad[:,4,:]=-np.sum(grad[:,[0,1,2,3,5,6,7,8],:],axis=1)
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
        # Nested grid refined around both declared synthetic wheel strips.
        breaks=[-.5,.32,1.28,2.02,2.98,4.]
        target=[.16,.12,.16,.12,.16]
        parts=[np.linspace(a,b,int(np.ceil((b-a)/h))*2**level+1) for a,b,h in zip(breaks[:-1],breaks[1:],target)]
        core=np.unique(np.concatenate(parts))
        midpoint=1.75
        xc=np.unique(np.r_[core,graded_side(core[0],midpoint-width/2,.16/2**level),graded_side(core[-1],midpoint+width/2,.16/2**level)])
        zc=[0.]
        for a,b in zip(BOUNDS[:-1],BOUNDS[1:]):zc.extend(np.linspace(a,b,2*2**level+1)[1:])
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
        self.hx=np.tile(np.diff(self.xc),nz);self.hz=np.repeat(np.diff(self.zc),nx)
        self.gp_basis=[(*shape([a,b]),w) for a,b,w in self.quadrature]
        origin=self.nodes[self.e[:,0]]
        self.gp_coords=np.stack([origin+np.stack([self.hx*(a+1)/2,self.hz*(b+1)/2],axis=1) for a,b,w in self.quadrature],axis=1)
        self.gp_weights=(self.hx*self.hz/4)[:,None]*np.array([w for a,b,w in self.quadrature])[None,:]
        self.gp_coords.setflags(write=False);self.gp_weights.setflags(write=False)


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
        # Exact elimination of element-centre Q9 displacement unknowns.
        # Those nodes belong to one element, so Kcc consists of 3x3 blocks.
        center=(3*self.e[:,4,None]+np.arange(3)).ravel()
        boundary=np.setdiff1d(np.arange(self.nd),center)
        nb=len(boundary);nc=len(center)
        Kcc=K[center][:,center].tocsr()
        rr=np.arange(nc).reshape(-1,3)
        blocks=np.empty((len(self.e),3,3))
        for i in range(3):
            for j in range(3):blocks[:,i,j]=np.asarray(Kcc[rr[:,i],rr[:,j]]).ravel()
        inverse=np.linalg.inv(blocks)
        rows=np.broadcast_to(rr[:,:,None],inverse.shape);cols=np.broadcast_to(rr[:,None,:],inverse.shape)
        invcc=coo_matrix((inverse.ravel(),(rows.ravel(),cols.ravel())),shape=(nc,nc)).tocsc()
        Kcb=K[center][:,boundary].tocsc();Kbc=Kcb.T
        S=(K[boundary][:,boundary]-Kbc@(invcc@Kcb)).tocsc();S.eliminate_zeros()
        freeb=np.flatnonzero(~np.isin(boundary,self.fixed))
        free=S[freeb][:,freeb];scale=1/np.sqrt(free.diagonal());D=diags(scale)
        A=(D@free@D).tocsc()
        groups=[np.flatnonzero(boundary[freeb]%3!=1),np.flatnonzero(boundary[freeb]%3==1)]
        lu=BlockSolver(A,groups)
        phase=np.tile(np.array([1.,1j,1.]),len(self.nodes))
        def real_solve(rhs):
            ub=np.zeros(nb);reduced=rhs[boundary]-Kbc@(invcc@rhs[center])
            ub[freeb]=scale*lu.solve(scale*reduced[freeb])
            u=np.empty(self.nd);u[boundary]=ub;u[center]=invcc@(rhs[center]-Kcb@ub)
            return u
        def linear_solve(rhsfree):
            rhs=np.zeros(self.nd,complex);rhs[self.free]=phase[self.free].conj()*rhsfree
            u=real_solve(rhs.real)+1j*real_solve(rhs.imag)
            return phase[self.free]*u[self.free]
        return dict(K=K,C=C,phase=phase,linear_solve=linear_solve,
                    condensed_DOF=len(freeb),eliminated_center_DOF=nc)

    def _gradient(self,sl,dn):
        grad=dn[None,:,:]*np.stack([2/self.hx[sl],2/self.hz[sl]],axis=1)[:,None,:]
        grad[:,4,:]=-np.sum(grad[:,[0,1,2,3,5,6,7,8],:],axis=1)
        return grad

    def _gp_part(self,u):
        strain=np.empty((len(self.e),9,6),complex)
        for lo in range(0,len(self.e),512):
            sl=slice(lo,min(lo+512,len(self.e)))
            uv=u[self.dofs[sl]].reshape(-1,9,3);reference=uv[:,4,:];delta=uv-reference[:,None,:]
            for q,(N,dn,w) in enumerate(self.gp_basis):
                grad=self._gradient(sl,dn)
                g=np.einsum('eia,eic->eac',grad,delta,optimize=True)
                modal=np.einsum('i,eic->ec',N,delta)+reference
                strain[sl,q,0]=g[:,0,0]
                strain[sl,q,1]=1j*self.k*modal[:,1]
                strain[sl,q,2]=g[:,1,2]
                strain[sl,q,3]=g[:,0,1]+1j*self.k*modal[:,0]
                strain[sl,q,4]=g[:,1,1]+1j*self.k*modal[:,2]
                strain[sl,q,5]=g[:,1,0]+g[:,0,2]
        return strain,self.gp_coords,self.gp_weights

    def gp_fields(self,u,u_low=None):
        strain,coords,w=self._gp_part(u)
        if u_low is not None and np.any(u_low):
            low,_,_=self._gp_part(u_low);strain+=low
        return strain,coords,w

    def rhs(self,C,p):
        out=np.zeros(self.nd,complex)
        for lo in range(0,len(self.e),512):
            sl=slice(lo,min(lo+512,len(self.e)));local=np.zeros((len(self.e[sl]),9,3),complex)
            for q,(N,dn,w) in enumerate(self.gp_basis):
                grad=self._gradient(sl,dn);gx=grad[:,:,0];gz=grad[:,:,1]
                stress=np.einsum('eij,ej->ei',C[self.layer[sl]],p[sl,q],optimize=True)
                weight=self.gp_weights[sl,q,None];modal=-1j*self.k*N[None,:]
                local[:,:,0]+=(gx*stress[:,0,None]+gz*stress[:,5,None]+modal*stress[:,3,None])*weight
                local[:,:,1]+=(gx*stress[:,3,None]+gz*stress[:,4,None]+modal*stress[:,1,None])*weight
                local[:,:,2]+=(gx*stress[:,5,None]+gz*stress[:,2,None]+modal*stress[:,4,None])*weight
            np.add.at(out,self.dofs[sl].ravel(),local.ravel())
        return out

    def solve(self,op,force,p=None):
        C=op['C'];K=op['K'];phase=op['phase']
        def action(v):return phase*(K@(phase.conj()*v))
        linear_solve=op['linear_solve']
        if p is None:p=np.zeros((len(self.e),9,6),complex)
        rhs=force+self.rhs(C,p);u=np.zeros(self.nd,complex)
        u[self.free]=linear_solve(rhs[self.free])
        low=np.zeros_like(u)
        best_norm=np.inf;best_u=u.copy();best_low=low.copy();previous_norm=np.inf;refinements=0
        for _ in range(8):
            eps,_,_=self.gp_fields(u,low)
            r=force-self.rhs(C,eps-p)
            relative=np.linalg.norm(r[self.free])/max(np.linalg.norm(rhs[self.free]),1.)
            if relative<best_norm:best_norm=relative;best_u=u.copy();best_low=low.copy()
            if relative<2e-13 or relative>=.95*previous_norm:break
            previous_norm=relative
            correction=linear_solve(r[self.free])
            high,error=two_sum(u[self.free],correction)
            low_part,extra=two_sum(low[self.free],error)
            u[self.free],carry=two_sum(high,low_part)
            low[self.free]=carry+extra;refinements+=1
        u=best_u;low=best_low
        eps,coords,w=self.gp_fields(u,low);stress=np.einsum('eij,eqj->eqi',C[self.layer],eps-p,optimize=True)
        assembled_relative=float(np.linalg.norm((action(u)+action(low)-rhs)[self.free])/max(np.linalg.norm(rhs[self.free]),1.))
        r=self.rhs(C,eps-p)-force;norm=max(np.linalg.norm(rhs[self.free]),1.)
        internal=self.rhs(C,eps)
        virtual_work=np.vdot(u,internal)+np.vdot(low,internal)
        energy=.5*np.real(virtual_work);qenergy=.5*np.real(np.einsum('eqi,eij,eqj,eq->',eps.conj(),C[self.layer],eps,w,optimize=True))
        modal_y_term=-1j*self.k*np.sum(stress[:,:,4]*w)
        fixed_z=self.fixed[self.fixed%3==2]
        balance=abs(r[fixed_z].sum()+force[2::3].sum()-modal_y_term)/max(np.linalg.norm(force),np.linalg.norm(rhs),1.)
        checks=dict(free_equilibrium=float(np.linalg.norm(r[self.free])/norm),energy=float(abs(energy-qenergy)/max(abs(qenergy),1e-20)),modal_vertical_balance=float(balance),hermitian_energy_imaginary=float(abs(np.imag(virtual_work))/max(abs(2*energy),1e-20)))
        return dict(u=u,u_low=low,strain=eps,stress=stress,p=p,coords=coords,weights=w,checks=checks,diagnostics=dict(assembled_residual_relative=assembled_relative,physical_refinements=refinements))

    def surface(self,u,x,u_low=None):
        result=[]
        for value in np.asarray(x):
            i=np.clip(np.searchsorted(self.xc,value,side='right')-1,0,len(self.xc)-2)
            xi=2*(value-self.xc[i])/(self.xc[i+1]-self.xc[i])-1;N,_=shape([xi,-1])
            value=N@u[self.dofs[i][2::3]]
            if u_low is not None:value+=N@u_low[self.dofs[i][2::3]]
            result.append(value)
        return np.asarray(result)

    def fields(self,result,points,C,p_at_points=None):
        points=np.asarray(points);fields=[]
        for x,z in points:
            ix=np.clip(np.searchsorted(self.xc,x,side='right')-1,0,len(self.xc)-2);iz=np.clip(np.searchsorted(self.zc,z,side='right')-1,0,len(self.zc)-2)
            e=iz*(len(self.xc)-1)+ix
            q=[2*(x-self.xc[ix])/(self.xc[ix+1]-self.xc[ix])-1,2*(z-self.zc[iz])/(self.zc[iz+1]-self.zc[iz])-1]
            N,dn=shape(q);grad=self._gradient(slice(e,e+1),dn)[0]
            def point_part(vector):
                uv=vector[self.dofs[e]].reshape(9,3);reference=uv[4];delta=uv-reference
                g=grad.T@delta;value=N@delta+reference
                eps=np.array([g[0,0],1j*self.k*value[1],g[1,2],g[0,1]+1j*self.k*value[0],g[1,1]+1j*self.k*value[2],g[1,0]+g[0,2]])
                return value,eps
            value,eps=point_part(result['u'])
            if 'u_low' in result:
                vl,el=point_part(result['u_low']);value+=vl;eps+=el
            permanent=np.zeros(6,complex) if p_at_points is None else np.asarray(p_at_points(x,z,self.layer[e]),complex)
            fields.append(np.r_[value,eps,C[self.layer[e]]@(eps-permanent)])
        return np.asarray(fields)

def patch_test():
    xx,zz=np.meshgrid([.1,.5,.9],[.2,.4,.6]);coords=np.c_[xx.ravel(),zz.ravel()]
    A=np.array([[.01,.02],[.03,.04],[.05,.06]]);b=np.array([.007,.008,.009]);uv=coords@A.T+b
    k=.17;q=[.27,-.31];B,_,N=strain_matrix(coords[None],q,k);v=N@uv
    expected=np.array([A[0,0],1j*k*v[1],A[2,1],1j*k*v[0]+A[1,0],A[1,1]+1j*k*v[2],A[0,1]+A[2,0]])
    error=float(abs(B[0]@uv.ravel()-expected).max())
    return dict(modal_affine_strain_error=error,passed=error<1e-12)
