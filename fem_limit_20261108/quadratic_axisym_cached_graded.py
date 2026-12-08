"""Nine-node axisymmetric FEM; direct material assembly, raw query gradients."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import sys
import numpy as np
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import splu
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'inverse_pinn_stiffness_29AA01_20261017'))
from fem import subdivisions,BOUNDS,NU,C_matrix

def shape(q):
    r,z=q
    def one(x):return np.array([x*(x-1)/2,1-x*x,x*(x+1)/2]),np.array([x-.5,-2*x,x+.5])
    a,da=one(r);b,db=one(z)
    return np.outer(b,a).ravel(),np.column_stack([np.outer(b,da).ravel(),np.outer(db,a).ravel()])

def geometry(coords,q):
    N,dn=shape(q);J=np.einsum('ia,eib->eab',dn,coords);det=np.linalg.det(J)
    if (det<=0).any():raise ValueError('nonpositive Jacobian')
    derivative=np.einsum('ia,eba->eib',dn,np.linalg.inv(J));radius=np.einsum('i,ei->e',N,coords[:,:,0])
    B=np.zeros((len(coords),4,18))
    B[:,0,::2]=derivative[:,:,0];B[:,1,1::2]=derivative[:,:,1]
    B[:,2,::2]=N[None,:]/radius[:,None]
    B[:,3,::2]=derivative[:,:,1];B[:,3,1::2]=derivative[:,:,0]
    return B,2*np.pi*radius*det

class Model:
    def __init__(self,level=0,extent=128.,homogeneous=False):
        self.level=level;self.extent=extent;self.homogeneous=homogeneous
        rc=subdivisions(extent,.03/2**level,1.15)
        # Only contact edges belong to the FE grid. Sensor coordinates are queries.
        contact=[];spacing=.001/2**level
        while spacing<.15:
            contact.extend([.15-spacing,.15+spacing]);spacing*=2
        rc=np.unique(np.round(np.r_[rc,.15,contact],12))
        z=[0.]
        for a,b,n in zip(BOUNDS[:-1],BOUNDS[1:],np.array([2,2,2,2,2,4])*2**level):z.extend(np.linspace(a,b,n+1)[1:])
        h=.04/2**level
        while z[-1]<extent-1e-10:
            z.append(min(extent,z[-1]+h))
            if z[-1]>=2.:h*=1.12
            else:h*=1+.06/2**level
        near=[];spacing=.001/2**level
        while spacing<BOUNDS[1]:near.append(spacing);spacing*=2
        zc=np.unique(np.r_[z,near])
        self.rc=rc;self.zc=zc
        self.r=np.sort(np.r_[rc,(rc[:-1]+rc[1:])/2]);self.z=np.sort(np.r_[zc,(zc[:-1]+zc[1:])/2])
        rr,zz=np.meshgrid(self.r,self.z);self.nodes=np.c_[rr.ravel(),zz.ravel()]
        nr=len(rc)-1;nz=len(zc)-1;stride=len(self.r)
        k,j=np.meshgrid(np.arange(nz),np.arange(nr),indexing='ij');n=(2*k*stride+2*j).ravel()
        self.e=np.stack([n+dz*stride+dr for dz in range(3) for dr in range(3)],axis=1)
        self.layer=np.repeat(np.minimum(np.searchsorted(BOUNDS[1:],(zc[:-1]+zc[1:])/2),6),nr)
        self.dofs=(2*self.e[:,:,None]+np.arange(2)).reshape(-1,18);self.nd=2*len(self.nodes)
        axis=np.arange(0,len(self.nodes),stride);far=axis+stride-1;bottom=np.arange(len(self.nodes)-stride,len(self.nodes))
        self.fixed=np.unique(np.r_[2*axis,2*far,2*bottom+1]);self.free=np.setdiff1d(np.arange(self.nd),self.fixed)
        self.force=np.zeros(self.nd)
        gp,gw=np.polynomial.legendre.leggauss(3)
        for i,(a,b) in enumerate(zip(rc[:-1],rc[1:])):
            if b>.15+1e-10:continue
            for q,w in zip(gp,gw):
                N,_=shape([q,-1]);rad=a+(q+1)*(b-a)/2
                self.force[self.dofs[i]]=self.force[self.dofs[i]]+np.ravel(np.column_stack([np.zeros(9),N*600e3*2*np.pi*rad*(b-a)/2*w]))

    def solve(self,E):
        self.E=np.asarray(E)*1e6
        self.C=C_matrix(self.E,np.full(7,.35) if self.homogeneous else NU)
        gp,gw=np.polynomial.legendre.leggauss(3)
        if not hasattr(self,'cache_parts'):
            parts=[None,None,None]
            unit=C_matrix(np.ones(7),NU)
            self.cache_ac=self.E[:5].copy()
            for lo in range(0,len(self.e),500):
                sl=slice(lo,min(lo+500,len(self.e)));coords=self.nodes[self.e[sl]]
                ke=np.zeros((len(coords),18,18))
                for a,wa in zip(gp,gw):
                    for b,wb in zip(gp,gw):
                        B,w=geometry(coords,[a,b]);ke+=np.einsum('eia,eij,ejb,e->eab',B,unit[self.layer[sl]],B,w*wa*wb,optimize=True)
                for group in range(3):
                    indices=self.layer[sl]
                    mask=indices<5 if group==0 else indices==group+4
                    if not mask.any():continue
                    d=self.dofs[sl][mask]
                    weights=self.E[indices[mask]] if group==0 else np.full(mask.sum(),1e6)
                    val=ke[mask]*weights[:,None,None]
                    rows=np.broadcast_to(d[:,:,None],val.shape);cols=np.broadcast_to(d[:,None,:],val.shape)
                    part=coo_matrix((val.ravel(),(rows.ravel(),cols.ravel())),shape=(self.nd,self.nd)).tocsc()
                    parts[group]=part if parts[group] is None else parts[group]+part
            self.cache_parts=parts
        if not np.array_equal(self.cache_ac,self.E[:5]):raise ValueError('Cache cannot change AC moduli')
        K=self.cache_parts[0]+float(E[-2])*self.cache_parts[1]+float(E[-1])*self.cache_parts[2]
        Kf=K[self.free][:,self.free];scale=1/np.sqrt(Kf.diagonal());D=diags(scale)
        lu=splu((D@Kf@D).tocsc(),permc_spec='MMD_AT_PLUS_A',options={'SymmetricMode':True})
        u=np.zeros(self.nd);u[self.free]=scale*lu.solve(scale*self.force[self.free])
        del Kf,D
        # The assembled matrix is a preconditioner. Evaluate the actual
        # variational residual using local displacement differences, which
        # annihilate rigid vertical translation before multiplication.
        from element_action import action as element_action
        if not hasattr(self,'kernel_B'):
            coords=self.nodes[self.e];bs=[];ws=[]
            for a,wa in zip(gp,gw):
                for b,wb in zip(gp,gw):
                    B,w=geometry(coords,[a,b]);B[:,:,17]=-B[:,:,1:17:2].sum(axis=2)
                    bs.append(B);ws.append(w*wa*wb)
            self.kernel_B=np.stack(bs);self.kernel_W=np.stack(ws)
            del bs,ws,coords,B,w
        kernel_B=self.kernel_B;kernel_W=self.kernel_W
        def action(uv,low):
            return element_action(kernel_B,kernel_W,self.C,self.layer,self.dofs,uv,low)
        def residual(uv,low):
            return self.force-action(uv,low)[0]
        low=np.zeros_like(u)
        residuals=[]
        # Residual correction retains the same physical matrix and load.
        for _ in range(8):
            res=residual(u,low);value=float(np.linalg.norm(res[self.free])/np.linalg.norm(self.force[self.free]));residuals.append(value)
            if value<1e-10:break
            du=np.zeros_like(u);du[self.free]=scale*lu.solve(scale*res[self.free])
            candidate=u+du
            # Error-free sum retains the low displacement bits rather than
            # discarding a correction below the high-component ULP.
            b=candidate-u
            error=(u-(candidate-b))+(du-b)+low
            high=candidate+error
            low_candidate=(candidate-high)+error
            if np.linalg.norm(residual(high,low_candidate)[self.free])>=np.linalg.norm(res[self.free]):break
            u=high;low=low_candidate
        internal,energy=action(u,low);res=internal-self.force
        external=.5*float(u@self.force+low@self.force)
        matrix_res=K@u-self.force
        checks=dict(free_equilibrium=float(np.linalg.norm(res[self.free])/np.linalg.norm(self.force[self.free])),vertical_reaction=float(abs(res[self.fixed[self.fixed%2==1]].sum()+self.force.sum())/self.force.sum()),external_work=abs(energy-external)/energy,load_relative=float(abs(self.force.sum()-600e3*np.pi*.15**2)/(600e3*np.pi*.15**2)),refinement_residuals=residuals,assembled_matrix_residual_diagnostic=float(np.linalg.norm(matrix_res[self.free])/np.linalg.norm(self.force[self.free])))
        work=.5*float(u@internal+low@internal)
        checks['energy']=float(abs(work-energy)/energy)
        return dict(u=u,u_low=low,E_MPa=np.asarray(E),checks=checks)

    def fields(self,s,pts):
        pts=np.asarray(pts);ir=np.clip(np.searchsorted(self.rc,pts[:,0],side='right')-1,0,len(self.rc)-2);iz=np.clip(np.searchsorted(self.zc,pts[:,1],side='right')-1,0,len(self.zc)-2)
        ids=iz*(len(self.rc)-1)+ir
        qr=2*(pts[:,0]-self.rc[ir])/(self.rc[ir+1]-self.rc[ir])-1;qz=2*(pts[:,1]-self.zc[iz])/(self.zc[iz+1]-self.zc[iz])-1
        disp=[];strain=[]
        for k,(r,z) in enumerate(zip(qr,qz)):
            N,_=shape([r,z]);B,_=geometry(self.nodes[self.e[ids[k]]][None],[r,z]);uv=s['u'][self.dofs[ids[k]]]
            uv_low=s.get('u_low',np.zeros_like(s['u']))[self.dofs[ids[k]]]
            disp.append(N@uv.reshape(9,2)+N@uv_low.reshape(9,2))
            B[0,:,17]=-B[0,:,1:17:2].sum(axis=1)
            uv=uv.copy();uv_low=uv_low.copy();uv[1::2]-=uv[17];uv_low[1::2]-=uv_low[17]
            strain.append(B[0]@uv+B[0]@uv_low)
        disp=np.asarray(disp);strain=np.asarray(strain)
        stress=np.einsum('qij,qj->qi',self.C[self.layer[ids]],strain)
        return disp,strain,stress

    def surface(self,s,radii):
        # Query a vanishing positive radius only for hoop-gradient evaluation;
        # interpolate vertical displacement at the exact axis independently.
        r=np.asarray(radii,float);out=[]
        for radius in r:
            i=np.clip(np.searchsorted(self.rc,radius,side='right')-1,0,len(self.rc)-2)
            q=2*(radius-self.rc[i])/(self.rc[i+1]-self.rc[i])-1
            N,_=shape([q,-1]);out.append((N@s['u'][self.dofs[i]].reshape(9,2)[:,1]+N@s.get('u_low',np.zeros_like(s['u']))[self.dofs[i]].reshape(9,2)[:,1])*1e6)
        return np.asarray(out)

def patch_test():
    # Exact quadratic polynomial, including r*z, and nonconstant hoop strain.
    r,z=np.meshgrid([.5,.9,1.3],[.1,.4,.7]);coords=np.c_[r.ravel(),z.ravel()]
    uv=np.c_[.03*coords[:,0]**2+.02*coords[:,0]*coords[:,1],-.01*coords[:,1]**2+.04*coords[:,0]*coords[:,1]]
    q=[.21,-.33];N,_=shape(q);point=N@coords;r,z=point
    expected=np.array([.06*r+.02*z,-.02*z+.04*r,.03*r+.02*z,.02*r+.04*z])
    B,_=geometry(coords[None],q);error=float(abs(B[0]@uv.ravel()-expected).max())
    return dict(quadratic_polynomial_strain_error=error,partition_unity_error=float(abs(N.sum()-1)),pass_gate=error<1e-12)
