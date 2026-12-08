from permanent import *
OUT=P
def extend(core,source,W,D,z_extension=None):
    m=Body.__new__(Body);m.q=core.q;m.level=1
    outer=np.arange(5,W/2+0.01,1);m.x=np.r_[-outer[::-1],core.x,outer];m.y=core.y.copy()
    dz=core.z[-1]-core.z[-2];m.z=np.r_[core.z,np.arange(4+dz,D-1e-9,dz),D] if D>4 else core.z.copy()
    if z_extension is not None:m.z=np.r_[core.z,np.asarray(z_extension)]
    m.nx=len(m.x)-1;m.ny=len(m.y)-1;m.nz=len(m.z)-1;nx,ny,nz=m.nx,m.ny,m.nz
    sx,sy,sz=source;ix=np.array([np.interp(m.x,sx,row) for row in sz]);top=np.array([np.interp(m.y,sy,ix[:,j]) for j in range(nx+1)]).T
    zz,yy,xx=np.meshgrid(m.z,m.y,m.x,indexing='ij');m.nodes=np.c_[xx.ravel(),yy.ravel(),zz.ravel()];m.nodes[:,2]+=np.tile(top.ravel(),nz+1)*np.repeat(np.maximum(1-m.z/4,0),(ny+1)*(nx+1));m.surface_reference=top
    k,j,i=np.meshgrid(np.arange(nz),np.arange(ny),np.arange(nx),indexing='ij');n=(k*(ny+1)*(nx+1)+j*(nx+1)+i).ravel();stride=(ny+1)*(nx+1)
    m.e=np.stack([n,n+1,n+nx+2,n+nx+1,n+stride,n+stride+1,n+stride+nx+2,n+stride+nx+1],axis=1)
    m.layer=np.repeat(np.searchsorted(np.array(Q['interfaces_m'])[1:-1],.5*(m.z[:-1]+m.z[1:])),nx*ny);m.dofs=(3*m.e[:,:,None]+np.arange(3)).reshape(-1,24);m.nd=3*len(m.nodes);m.top=np.arange(stride);bottom=m.top+nz*stride
    edges=np.flatnonzero(np.isclose(abs(m.nodes[:,0]),W/2));ends=np.flatnonzero(np.isclose(m.nodes[:,1],0)|np.isclose(m.nodes[:,1],152.4));m.fixed=np.unique(np.r_[3*bottom,3*bottom+1,3*bottom+2,3*edges,3*ends+1]);m.free=np.setdiff1d(np.arange(m.nd),m.fixed)
    bs=[];ws=[];qs=[]
    for gp in np.array(np.meshgrid(*[[-1/np.sqrt(3),1/np.sqrt(3)]]*3)).reshape(3,-1).T:
        b,w,N=geometry_B(m.nodes[m.e],gp);bs.append(b);ws.append(w);qs.append(np.einsum('i,eij->ej',N,m.nodes[m.e]))
    m.B=np.stack(bs,1);m.w=np.stack(ws,1);m.qcoords=np.stack(qs,1);div=m.B[:,:,:3,:].sum(2);av=np.einsum('eqa,eq->ea',div,m.w)/m.w.sum(1)[:,None];m.B[:,:,:3,:]+=(av[:,None,None,:]-div[:,:,None,:])/3
    mask=(abs(m.qcoords[:,:,0]).max(1)<4)&(m.qcoords[:,:,2].max(1)<4)
    assert np.allclose(m.qcoords[mask],core.qcoords,atol=1e-12,rtol=0);assert np.allclose(m.B[mask],core.B,atol=1e-11,rtol=0)
    aff=np.array([[.1,.2,.3],[.4,-.2,.5],[-.1,.6,.7]]);err=float(abs(m.strains((m.nodes@aff.T).ravel())-np.array([.1,-.2,.7,.6,1.1,.2])).max());assert err<1e-10
    m.info=dict(nodes=len(m.nodes),elements=len(m.e),DOF=m.nd,domain_width_m=W,domain_depth_m=D,common_core_geometry_and_B_preserved=True,Bbar_affine_error=err)
    return m,mask

def load(m,half=.25,wander=0):
    offsets,weights=np.polynomial.hermite.hermgauss(161) if wander else (np.array([0.]),np.array([np.sqrt(np.pi)]))
    offsets=offsets*np.sqrt(2)*wander;weights=weights/np.sqrt(np.pi)
    centers=np.array([-.9,.9])[:,None]+offsets[None,:];cs=centers.ravel();ps=np.tile(weights,2);normal=80000/(152.4*2*half);gp,gw=np.polynomial.legendre.leggauss(16);force=np.zeros(m.nd)
    def pressure(x):
        t=(x[:,None]-cs[None,:])/half
        return normal*(np.where(abs(t)<1,.5*(1+np.cos(np.pi*t)),0)*ps).sum(1)
    for i,(a,b) in enumerate(zip(m.x[:-1],m.x[1:])):
        cuts=sorted(set([a,b]+[v for c in cs for v in [c-half,c+half] if a<v<b]));vals=np.zeros(2)
        for lo,hi in zip(cuts[:-1],cuts[1:]):
            xp=(lo+hi)/2+(hi-lo)*gp/2;t=(xp-a)/(b-a);pr=pressure(xp);vals+=np.array([sum(gw*pr*(1-t)),sum(gw*pr*t)])*(hi-lo)/2
        for j in range(m.ny):
            for jj in [j,j+1]:
                for ii in [i,i+1]:force[3*(jj*(m.nx+1)+ii)+2]+=vals[ii-i]*(m.y[j+1]-m.y[j])/2
    assert abs(force.sum()-80000)<1e-6;m.force=force
    return dict(axle_force_N=float(force.sum()),strip_halfwidth_m=half,wander_sigma_m=wander,peak_cycle_average_pressure_Pa=float(pressure(np.linspace(-4,4,16001)).max()),wander_quadrature='161-point Gaussian Hermite; same lateral shift for both wheelpaths')

def statefile(name,m,s):
    np.savez_compressed(OUT/(name+'_STATE.npz'),nodes_m=m.nodes,elements=m.e,physical_layer_no=np.array(Q['layer_numbers'])[m.layer],displacement_unloaded_m=s['u'].reshape(-1,3),permanent_strain=s['p'],stress_unloaded_Pa=s['stress'],gauss_xyz_m=m.qcoords,gauss_weights_m3=m.w,top_nodes=m.top,x_grid=m.x,y_grid=m.y,z_grid=m.z)

