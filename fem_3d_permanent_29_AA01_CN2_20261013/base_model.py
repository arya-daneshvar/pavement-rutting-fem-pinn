"""Connected seven-layer, three-dimensional, small-strain HEX8 FEM."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','1')
from pathlib import Path
import json,time,hashlib,gc
import numpy as np,pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
from scipy.interpolate import RegularGridInterpolator
P=Path(__file__).resolve().parent;ROOT=P.parent;A=ROOT/'fem_validation_29_AA01_CN2_201804_202212'
SIGNS=np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]],float)
def save(name,obj):(P/name).write_text(json.dumps(obj,indent=2,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item() if isinstance(x,np.generic) else str(x))+'\n')
def shape(q):
    factors=1+SIGNS*q;N=np.prod(factors,axis=1)/8;dn=np.empty((8,3))
    for j in range(3):dn[:,j]=SIGNS[:,j]*np.prod(factors[:,[k for k in range(3) if k!=j]],axis=1)/8
    return N,dn
def elasticity(E,nu):
    E=np.asarray(E);nu=np.asarray(nu);G=E/(2*(1+nu));lam=E*nu/((1+nu)*(1-2*nu));C=np.zeros((*E.shape,6,6));C[...,:3,:3]=lam[...,None,None]
    for i in range(3):C[...,i,i]+=2*G
    for i in range(3,6):C[...,i,i]=G
    return C
def geometry_B(coords,q):
    N,dn=shape(q);J=np.einsum('ia,eib->eab',dn,coords);det=np.linalg.det(J)
    if (det<=0).any():raise ValueError('Nonpositive HEX8 Jacobian')
    der=np.einsum('ia,eba->eib',dn,np.linalg.inv(J));B=np.zeros((len(coords),6,24))
    for i in range(8):
        dx,dy,dz=der[:,i].T;B[:,0,3*i]=dx;B[:,1,3*i+1]=dy;B[:,2,3*i+2]=dz;B[:,3,3*i]=dy;B[:,3,3*i+1]=dx;B[:,4,3*i+1]=dz;B[:,4,3*i+2]=dy;B[:,5,3*i]=dz;B[:,5,3*i+2]=dx
    return B,det,N
def material(q):
    d=pd.read_csv(A/'ASPHALT_DYNAMIC_TESTS_LINKED.csv');d=d[d.FIELD_SET==1];T=q['material']['temperature_C'];f=q['material']['frequency_Hz'];out=[];Es={}
    for layer in [7,6,4,3]:
        vals=[]
        for sid,g in d[d.LAYER_NO==layer].groupby('TST_ID'):
            atT=[]
            for freq,h in g.groupby('TEST_FREQUENCY'):
                h=h.sort_values('TEST_TEMPERATURE');assert h.TEST_TEMPERATURE.min()<=T<=h.TEST_TEMPERATURE.max()
                atT.append((freq,np.exp(np.interp(T,h.TEST_TEMPERATURE,np.log(h.storage_MPa)))))
            atT=np.array(sorted(atT));assert atT[0,0]<=f<=atT[-1,0]
            val=np.exp(np.interp(np.log(f),np.log(atT[:,0]),np.log(atT[:,1])));vals.append(val);out.append(dict(physical_layer=layer,TST_ID=int(sid),temperature_C=T,frequency_Hz=f,storage_MPa=val,source='measured complex modulus, interpolated; effective elastic approximation'))
        Es[layer]=float(np.exp(np.mean(np.log(vals))))
    Es[5]=float(np.sqrt(Es[6]*Es[4]));Es[2]=q['material']['granular_E_MPa'];Es[1]=q['material']['subgrade_E_MPa']
    pd.DataFrame(out).to_csv(P/'MATERIAL_SOURCE_INTERPOLATION.csv',index=False)
    records=[dict(physical_layer=k,E_MPa=Es[k],nu=nu,evidence='measured storage-modulus approximation' if k in [7,6,4,3] else 'assumed adjacent-layer interpolation' if k==5 else 'assumed, uncalibrated') for k,nu in zip(q['layer_numbers'],q['material']['Poisson'])]
    pd.DataFrame(records).to_csv(P/'MATERIALS_USED.csv',index=False);return np.array([Es[k] for k in q['layer_numbers']])*1e6
def surface_data():
    d=pd.read_parquet(A/'NATIVE_LASER_POINTS.parquet',filters=[('VISIT_NO','==','29AA01SD')]);rows=[];stations=[];x=np.linspace(-1.52663,1.52663,801)
    for station,g in d.groupby('STATION',sort=True):
        g=g.sort_values('TRANS_OFFSET');offset=g.TRANS_OFFSET.to_numpy();center=.5*(offset[0]+offset[-1]);rows.append(-.001*np.interp(x,offset-center,g.NORMALIZED_ELEVATION));stations.append(station)
    return x,np.array(stations),np.array(rows)
def subdivide_near(values,center,refine,radius=1.5):
    out=[]
    for a,b in zip(values[:-1],values[1:]):
        n=refine if min(abs(a-center),abs(b-center))<radius else 1
        out.extend(np.linspace(a,b,n+1)[:-1])
    return np.r_[out,values[-1]]
class Mesh:
    def __init__(self,q,level,source,width=None,depth=None):
        self.q=q;self.level=level;W=width or q['width_m'];D=depth or q['depth_m'];yc=q['load']['station_m'];xc=q['load']['x_m'];refine=q['mesh_levels'][level]['refine']
        positive=np.array([0,.075,.15,.3,.6,1,1.5,2,3,W/2]);positive=np.unique(positive[positive<=W/2]);self.x=subdivide_near(np.r_[-positive[:0:-1],positive],xc,refine)
        local=np.array([0,.075,.15,.3,.6,1,1.5,2,3,5,10]);self.y=np.unique(np.r_[np.linspace(0,q['length_m'],11),yc-local,yc+local]);self.y=subdivide_near(self.y,yc,refine);self.y=self.y[(self.y>=0)&(self.y<=q['length_m'])]
        bounds=np.array(q['interfaces_m']);bounds[-1]=D;z=[]
        for k,n in enumerate(q['mesh_levels'][level]['counts']):z.extend(np.linspace(bounds[k],bounds[k+1],n+1)[:-1])
        self.z=np.r_[z,D];nx=len(self.x)-1;ny=len(self.y)-1;nz=len(self.z)-1;self.nx=nx;self.ny=ny;self.nz=nz
        yy,xx=np.meshgrid(self.y,self.x,indexing='ij');sx,sy,sz=source;interpx=np.array([np.interp(self.x,sx,row) for row in sz]);top=np.array([np.interp(self.y,sy,interpx[:,j]) for j in range(nx+1)]).T
        zz,ygrid,xgrid=np.meshgrid(self.z,self.y,self.x,indexing='ij');nodes=np.c_[xgrid.ravel(),ygrid.ravel(),zz.ravel()];nodes[:,2]+=np.tile(top.ravel(),nz+1)*np.repeat(1-self.z/D,(ny+1)*(nx+1));self.nodes=nodes;self.surface_reference=top
        k,j,i=np.meshgrid(np.arange(nz),np.arange(ny),np.arange(nx),indexing='ij');n=(k*(ny+1)*(nx+1)+j*(nx+1)+i).ravel();stride=(ny+1)*(nx+1);self.e=np.stack([n,n+1,n+nx+2,n+nx+1,n+stride,n+stride+1,n+stride+nx+2,n+stride+nx+1],axis=1)
        self.layer=np.repeat(np.searchsorted(bounds[1:-1],.5*(self.z[:-1]+self.z[1:])),nx*ny);self.dofs=(3*self.e[:,:,None]+np.arange(3)).reshape(-1,24);self.nd=3*len(nodes);self.top=np.arange(stride);bottom=self.top+nz*stride
        edges=np.flatnonzero(np.isclose(abs(nodes[:,0]),W/2));ends=np.flatnonzero(np.isclose(nodes[:,1],0)|np.isclose(nodes[:,1],q['length_m']));self.fixed=np.unique(np.r_[3*bottom,3*bottom+1,3*bottom+2,3*edges,3*ends+1]);self.free=np.setdiff1d(np.arange(self.nd),self.fixed)
        bs=[];ws=[];qs=[];gauss=np.array(np.meshgrid(*[[-1/np.sqrt(3),1/np.sqrt(3)]]*3)).reshape(3,-1).T
        for gp in gauss:
            B,det,N=geometry_B(nodes[self.e],gp);bs.append(B);ws.append(det);qs.append(np.einsum('i,eij->ej',N,nodes[self.e]))
        self.B=np.stack(bs,axis=1);self.w=np.stack(ws,axis=1);self.qcoords=np.stack(qs,axis=1)
        self.force=self.disk_load(q['load']['pressure_Pa'],q['load']['radius_m'],xc,yc)
        self.info=dict(level=level,nodes=len(nodes),elements=len(self.e),DOF=self.nd,nx=nx,ny=ny,nz=nz,min_jacobian=float(self.w.min()),domain_width_m=W,domain_depth_m=D,total_vertical_load_N=float(self.force[2::3].sum()),whole_section_connected=True)
    def disk_load(self,pressure,radius,xc,yc):
        f=np.zeros(self.nd);gp,gw=np.polynomial.legendre.leggauss(24);rr=(gp+1)*radius/2;rw=gw*radius/2;angles=(np.arange(96)+.5)*2*np.pi/96
        for r,w in zip(rr,rw):
            x=xc+r*np.cos(angles);y=yc+r*np.sin(angles);forces=np.full(len(angles),pressure*r*w*2*np.pi/len(angles));ix=np.searchsorted(self.x,x)-1;iy=np.searchsorted(self.y,y)-1;tx=(x-self.x[ix])/(self.x[ix+1]-self.x[ix]);ty=(y-self.y[iy])/(self.y[iy+1]-self.y[iy]);n=iy*(self.nx+1)+ix
            for idx,weight in [(n,(1-tx)*(1-ty)),(n+1,tx*(1-ty)),(n+self.nx+1,(1-tx)*ty),(n+self.nx+2,tx*ty)]:np.add.at(f,3*idx+2,forces*weight)
        assert abs(f.sum()-pressure*np.pi*radius**2)<1e-7
        return f
    def interpolate_surface(self,u,x,y):
        interp=RegularGridInterpolator((self.y,self.x),u[3*self.top+2].reshape(self.ny+1,self.nx+1));return interp(np.c_[y,x])
def solve(mesh,E,nu,retain=True):
    start=time.monotonic();C=elasticity(E[mesh.layer],np.array(nu)[mesh.layer]);ke=np.einsum('eqia,eij,eqjb,eq->eab',mesh.B,C,mesh.B,mesh.w,optimize=True)
    rows=np.broadcast_to(mesh.dofs[:,:,None],ke.shape).ravel();cols=np.broadcast_to(mesh.dofs[:,None,:],ke.shape).ravel();K=coo_matrix((ke.ravel(),(rows,cols)),shape=(mesh.nd,mesh.nd)).tocsc();del ke,rows,cols
    lu=splu(K[mesh.free][:,mesh.free],permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=0.,options={'SymmetricMode':True});u=np.zeros(mesh.nd);u[mesh.free]=lu.solve(mesh.force[mesh.free]);strain=np.einsum('eqia,ea->eqi',mesh.B,u[mesh.dofs],optimize=True);stress=np.einsum('eij,eqj->eqi',C,strain)
    internal=K@u;equilibrium=np.linalg.norm((internal-mesh.force)[mesh.free])/np.linalg.norm(mesh.force[mesh.free]);reactions=float((internal-mesh.force)[mesh.fixed[mesh.fixed%3==2]].sum());external=float(mesh.force[2::3].sum());energy=.5*float(u@internal);gauss_energy=.5*float(np.einsum('eqi,eqi,eq->',strain,stress,mesh.w));linearwork=.5*float(mesh.force@u)
    checks=dict(free_equilibrium_relative=float(equilibrium),vertical_reaction_relative=abs(reactions+external)/external,energy_quadrature_relative=abs(energy-gauss_energy)/max(abs(energy),1e-30),energy_external_work_relative=abs(energy-linearwork)/max(abs(energy),1e-30),strain_energy_J=energy,vertical_reaction_N=reactions,load_unload_residual_m=0.,elastic_unload='zero RHS gives zero displacement; no plastic/residual evolution',solve_seconds=time.monotonic()-start)
    checks['pass']=max(checks[k] for k in ['free_equilibrium_relative','vertical_reaction_relative','energy_quadrature_relative','energy_external_work_relative'])<1e-8
    out=dict(u=u,strain=strain,stress=stress,checks=checks,stress_rms_Pa=float(np.sqrt(np.einsum('eqi,eqi,eq->',stress,stress,mesh.w)/mesh.w.sum())),strain_rms=float(np.sqrt(np.einsum('eqi,eqi,eq->',strain,strain,mesh.w)/mesh.w.sum())))
    return out
def patch_checks():
    affine=np.array([[.1,.2,.3],[.4,-.2,.5],[-.1,.6,.7]]);coords=SIGNS@np.array([[1,.1,.2],[0,2,.1],[0,0,1.5]])+np.array([.3,.7,1]);coords[6]+=[.08,.03,.06];B,det,_=geometry_B(coords[None],[.2,-.3,.4]);expected=np.array([affine[0,0],affine[1,1],affine[2,2],affine[0,1]+affine[1,0],affine[1,2]+affine[2,1],affine[0,2]+affine[2,0]]);err=float(abs(B[0]@(coords@affine.T).ravel()-expected).max());assert err<1e-12
    rigid=np.tile([.02,-.04,.01],8);rigiderr=float(abs(B[0]@rigid).max());assert rigiderr<1e-12
    rotation=np.array([[0,-.2,.3],[.2,0,-.4],[-.3,.4,0]]);rot=float(abs(B[0]@(coords@rotation.T).ravel()).max());assert rot<1e-12
    # Eight-element assembled patch: constant affine strain gives zero interior force.
    nodes=np.array([[x,y,z] for z in range(3) for y in range(3) for x in range(3)],float);force=np.zeros(81);C=elasticity(np.array(1e8),np.array(.3))
    for k in range(2):
        for j in range(2):
            for i in range(2):
                n=k*9+j*3+i;e=np.array([n,n+1,n+4,n+3,n+9,n+10,n+13,n+12]);fe=np.zeros(24)
                for gp in np.array(np.meshgrid(*[[-1/np.sqrt(3),1/np.sqrt(3)]]*3)).reshape(3,-1).T:
                    b,w,_=geometry_B(nodes[e][None],gp);fe+=b[0].T@(C@(b[0]@(nodes[e]@affine.T).ravel()))*w[0]
                np.add.at(force,(3*e[:,None]+np.arange(3)).ravel(),fe)
    patch=float(np.linalg.norm(force[39:42])/1e8);assert patch<1e-12
    save('ELEMENT_VERIFICATION.json',dict(affine_strain_error=err,rigid_translation_error=rigiderr,rigid_rotation_error=rot,assembled_patch_interior_force_relative=patch,pass_gate=True))
