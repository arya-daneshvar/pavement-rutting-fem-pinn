"""Independent FWD inversion and swept 3D finite-element truck response."""
import math
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu
from scipy.optimize import least_squares
from scipy.ndimage import gaussian_filter1d
from data import WIDTH, sheet

X = np.linspace(.125, WIDTH - .125, 181)
from hex8 import Mesh, Operator, elasticity, extend, flow, self_checks, tensor_norm

# Layer order is top down, per MnDOT layer workbook.
THICKNESS = np.array([.038, .102, .305])
NU = np.array([.35, .35, .35, .40])
FWD_EARLIEST = pd.Timestamp("2017-11-15")
LEVELS = np.array([5., 20., 35.])
# Reference E ratio and T slopes are scenario assumptions. One bound-stack
# amplitude is inferred because the shallow lifts cannot be separated well.
BOUND_REF = np.array([3500., 2100.])
T_SLOPE = np.array([.070, .047])
FWD_RADII = np.array([0,.2032,.3048,.4572,.6096,.9144,1.2192,1.524,1.8288])
TIRE_SPECS = [
    (11700, .0254*49.75, 1, .245, 689e3),
    (17650, .0254*46, 2, .23, 689e3),
    (16450, .0254*46, 2, .23, 689e3),
    (16800, .0254*48.25, 2, .19, 758e3),
    (17100, .0254*48.25, 2, .19, 758e3),
]
WANDER = .10  # standard deviation in m, no pass offsets in the supplied files
INTEGRATION_HALF_LENGTH = 2.5

def moduli(p, t):
    return np.r_[BOUND_REF*p[0]*np.exp(-T_SLOPE*(np.clip(t,2,45)-20)), p[1:]]

def q9(q):
    def basis(a):
        return np.array([a*(a-1)/2,1-a*a,a*(a+1)/2]), np.array([a-.5,-2*a,a+.5])
    a, da = basis(q[0])
    b, db = basis(q[1])
    return np.outer(b,a).ravel(), np.column_stack((np.outer(b,da).ravel(),np.outer(db,a).ravel()))

class Axisymmetric:
    """Bonded Q9 circular-load model, four independently assembled layer matrices."""
    def __init__(self, radius, refine=False, extent=24.):
        r = extend([0,.035,.075,.11,radius,.20,.28,.4,.55,.75,1.,1.3,1.7,2.2],extent,1.37)
        ends = np.r_[0,np.cumsum(THICKNESS)]
        z = np.r_[0,np.concatenate([np.linspace(a,b,n+1)[1:] for a,b,n in
                                     zip(ends[:-1],ends[1:],[2,3,4])])]
        z = extend(np.r_[z,z[-1]+.14,z[-1]+.32,z[-1]+.55],extent,1.38)
        if refine:
            r = np.sort(np.r_[r,(r[:-1]+r[1:])/2])
            z = np.sort(np.r_[z,(z[:-1]+z[1:])/2])
        nr, nz = 2*len(r)-1, 2*len(z)-1
        k, j = np.meshgrid(np.arange(len(z)-1),np.arange(len(r)-1),indexing="ij")
        k, j = k.ravel(), j.ravel()
        elem = np.stack([2*k*nr+2*j+a*nr+b for a in range(3) for b in range(3)],axis=1)
        dof = (2*elem[:,:,None]+np.arange(2)).reshape(-1,18)
        dr, dz = np.diff(r)[j], np.diff(z)[k]
        self.dr, self.r = dr, r
        layer = np.searchsorted(ends[1:],(z[:-1]+z[1:])[k]/2)
        cu = elasticity(np.ones(4),NU)[:,[0,2,1,5],:][:,:,[0,2,1,5]]
        ke = np.zeros((len(elem),18,18))
        gp, gw = np.polynomial.legendre.leggauss(3)
        for a, wa in zip(gp,gw):
            for b, wb in zip(gp,gw):
                n, dn = q9([a,b])
                rr = r[j]+(a+1)*dr/2
                B = np.zeros((len(elem),4,18))
                B[:,0,::2] = 2*dn[:,0]/dr[:,None]
                B[:,1,1::2] = 2*dn[:,1]/dz[:,None]
                B[:,2,::2] = n/rr[:,None]
                B[:,3,::2] = B[:,1,1::2]
                B[:,3,1::2] = B[:,0,::2]
                weight = 2*np.pi*rr*dr*dz/4*wa*wb
                ke += np.einsum("eia,eij,ejb,e->eab",B,cu[layer],B,weight,optimize=True)
        shape = (2*nr*nz,)*2
        self.parts = []
        for ell in range(4):
            q = layer==ell
            d, ksub = dof[q], ke[q]*1e6
            rows = np.broadcast_to(d[:,:,None],ksub.shape)
            cols = np.broadcast_to(d[:,None,:],ksub.shape)
            self.parts.append(coo_matrix((ksub.ravel(),(rows.ravel(),cols.ravel())),shape=shape).tocsc())
        self.force = np.zeros(shape[0])
        for i in np.flatnonzero(r[1:]<=radius+1e-10):
            for q,w in zip(gp,gw):
                n,_ = q9([q,-1])
                rr = r[i]+(q+1)*dr[i]/2
                self.force[dof[i,1::2]] += n*2*np.pi*rr*dr[i]/2*w*600e3
        if not np.isclose(self.force.sum(),600e3*np.pi*radius**2):
            raise ValueError("FWD reaction load mismatch")
        axis = np.arange(nz)*nr
        fixed = np.r_[2*axis,2*(axis+nr-1),2*np.arange(nr*(nz-1),nr*nz)+1]
        self.free = np.setdiff1d(np.arange(shape[0]),fixed)
        self.parts = [k[self.free][:,self.free] for k in self.parts]
        self.query = np.zeros((len(FWD_RADII),shape[0]))
        for k0, a in enumerate(FWD_RADII):
            i = np.searchsorted(r,a,side="right")-1
            n,_ = q9([2*(a-r[i])/dr[i]-1,-1])
            self.query[k0,dof[i,1::2]] = n
        self.query = self.query[:,self.free]

    def solve(self,e):
        A = sum(k*v for k,v in zip(self.parts,e))
        scale = 1/np.sqrt(A.diagonal())
        D = diags(scale)
        f = self.force[self.free]
        factor = splu((D@A@D).tocsc(),permc_spec="MMD_AT_PLUS_A",options={"SymmetricMode":True})
        u = scale*factor.solve(scale*f)
        err = np.linalg.norm(A@u-f)/np.linalg.norm(f)
        if err > 1e-8:
            raise ValueError(f"FWD equilibrium {err}")
        return (self.query@u)*1e6

def fwd_fit(data, output):
    drops = sheet(data,"FWD Data")
    drops["day"] = pd.to_datetime(drops.SESSION_DATE,format="%m-%d-%Y")
    sections = sheet(data,"Section Location").set_index("LANE_NAME")
    obs = []
    for (day,lane,n),g in drops.groupby(["day","LANE","STATION"]):
        # Compare the approximately 40-kN drop; normalize its small pressure
        # difference to 600 kPa using the declared elastic approximation.
        sample = g.loc[(g.STRESS_KPA-600).abs().idxmin()]
        vals = sample[[f"DEFLECTION_{i}_MICRONS" for i in range(1,10)]].to_numpy(float)
        if not (vals>0).all():
            continue
        offset = sample[[f"SENSOR_OFFSET_X{i}_MM" for i in range(1,10)]].to_numpy(float)/1000
        if not np.allclose(offset,FWD_RADII,atol=.001):
            raise ValueError("Unexpected FWD sensor offsets")
        c = sections.loc[lane]
        mapping = np.array([math.cos(math.radians(c.CELL_START_LAT)),1.])
        orig = np.array([c.CELL_START_LONG,c.CELL_START_LAT])
        axis = (np.array([c.CELL_END_LONG,c.CELL_END_LAT])-orig)*mapping
        loc = (np.array([sample.LONGITUDE,sample.LATITUDE])-orig)*mapping
        gps_station = c.CELL_START_STATION+(loc@axis)/(axis@axis)*(c.CELL_END_STATION-c.CELL_START_STATION)
        obs.append(dict(day=day,lane=lane,index=n,station=7600+50*n,
                        gps_station=gps_station,delta_station_ft=gps_station-(7600+50*n),
                        temp=sample.SURFACE_INFRARED_TEMP_C,pressure=sample.STRESS_KPA,
                        radius=sample.RADIUS_PLATE_MM/1000,observed=vals*(600/sample.STRESS_KPA)))
    model = Axisymmetric(np.median([v["radius"] for v in obs]))
    shared = {}
    predictions, parameters = [], []
    for lane in ("Inside","Outside"):
        for n in range(1,9):
            target = [o for o in obs if o["lane"]==lane and o["index"]==n]
            fit = [o for o in target if o["day"]<=FWD_EARLIEST]
            def score(lp):
                p = np.exp(lp)
                err = np.concatenate([np.log(model.solve(moduli(p,o["temp"]))/o["observed"]) for o in fit])
                # Weak regularization prevents implausible compensation across layers.
                return np.r_[err,.15*(lp-np.log([1,70,70]))]
            opt = least_squares(score,np.log([1,70,70]),
                                bounds=(np.log([.15,20,20]),np.log([5,320,200])))
            p = np.exp(opt.x)
            shared[(lane,7600+50*n)] = p
            parameters.append(dict(lane=lane,station=7600+50*n,bound_scale=p[0],
                                   hma_20_mpa=moduli(p,20)[0],ccpr_20_mpa=moduli(p,20)[1],
                                   base_mpa=p[1],clay_mpa=p[2],jacobian_condition=np.linalg.cond(opt.jac[:-3])))
            for o in target:
                pred = model.solve(moduli(p,o["temp"]))
                row = {key:val for key,val in o.items() if key!="observed"}
                predictions.extend({**row,"split":"fit" if o in fit else "diagnostic",
                                    "radius_m":rr,"actual_um":y,"model_um":yh}
                                   for rr,y,yh in zip(FWD_RADII,o["observed"],pred))
    pd.DataFrame(parameters).to_csv(output/"fwd_moduli.csv",index=False)
    pd.DataFrame(predictions).to_csv(output/"fwd_bowls.csv",index=False)
    probe = shared[("Inside",7800)]
    fine = Axisymmetric(np.median([v["radius"] for v in obs]),refine=True)
    base, ref = model.solve(moduli(probe,20)),fine.solve(moduli(probe,20))
    return shared, float(np.linalg.norm(base-ref)/np.linalg.norm(ref))

def interval_shape(a,b,lo,hi):
    l, r = max(a,lo), min(b,hi)
    if r<=l:
        return np.zeros(2)
    xi = ((l+r)/2-a)/(b-a)
    return (r-l)*np.array([1-xi,xi])

def truck_load(mesh):
    """Exact swept, travel-normalized rectangular tire load, right half axle."""
    f = np.zeros(mesh.nd)
    nx = len(mesh.x)
    track_weight = np.zeros((len(mesh.y)-1,2))
    for axle_lbs,center,tires,width,pressure in TIRE_SPECS:
        load = axle_lbs*4.448221615/(2*tires)
        length = load/(width*pressure)
        # The sweep of a rectangular patch over a finite pass interval gives a
        # constant interior and linear ramps at both longitudinal ends.
        for j,(a,b) in enumerate(zip(mesh.y[:-1],mesh.y[1:])):
            edge = INTEGRATION_HALF_LENGTH
            breaks = np.unique(np.clip([a,b,-edge-length/2,-edge+length/2,
                                       edge-length/2,edge+length/2],a,b))
            pair = np.zeros(2)
            for l,r in zip(breaks[:-1],breaks[1:]):
                for g in (-1/np.sqrt(3),1/np.sqrt(3)):
                    y = (l+r)/2+g*(r-l)/2
                    coverage = max(0,min(edge,y+length/2)-max(-edge,y-length/2))/length
                    dy = (y-a)/(b-a)
                    pair += np.array([1-dy,dy])*coverage*(r-l)/2
            track_weight[j] = pair
        offsets = [0] if tires==1 else [-.155,.155]
        for off in offsets:
            for i,(a,b) in enumerate(zip(mesh.x[:-1],mesh.x[1:])):
                ix = interval_shape(a,b,center+off-width/2,center+off+width/2)
                if not ix.any():
                    continue
                for j,iy in enumerate(track_weight):
                    for dy in range(2):
                        for dx in range(2):
                            f[3*((j+dy)*nx+i+dx)+2] += (load/width)*ix[dx]*iy[dy]
    expected = sum(v[0] for v in TIRE_SPECS)*4.448221615/2*(2*INTEGRATION_HALF_LENGTH)
    if not np.isclose(f.sum(),expected,rtol=1e-10):
        raise ValueError(f"Truck load integration {f.sum()} vs {expected}")
    return f

def truck_mesh(refine=False, extent=12.):
    cfg = {"layers":[{"type":k,"thickness_m":v} for k,v in
                     zip(("hma","hma","aggregate","subgrade"),[*THICKNESS,0])]}
    return Mesh(cfg,refine=refine,extent=extent)

def kernels(mesh, f, p, save_fields=False):
    z = mesh.centers[:,2]
    er = moduli(p,20)[mesh.layer]*1e6
    ref = Operator(mesh,elasticity(er,NU[mesh.layer]),np.full(len(er),20),direct=True)
    x = np.linspace(-.5,WIDTH+.5,281)
    points = np.c_[abs(x-WIDTH/2),np.zeros((len(x),2))]
    weights = np.array([.24,1.,.04,.012])  # fixed relative flow susceptibility
    fields, results, checks = [], [], []
    for T in LEVELS:
        # Treat the temperature channels as layer/pavement proxies, with a
        # reduced temperature fluctuation in the lower bound lift.
        et = moduli(p,T)[mesh.layer]*1e6
        et[mesh.layer==1] = moduli(p,20+.8*(T-20))[1]*1e6
        op = Operator(mesh,elasticity(et,NU[mesh.layer]),np.full(len(er),T),direct=True)
        _, strain, check = op.solve(f)
        stress = np.einsum("eij,qej->qei",op.C,strain)
        ep = flow(stress,er,compaction=.45) * weights[mesh.layer][None,:,None]
        # The representative swept load is converted to a local normalized
        # spatial basis by the global fitted accumulation coefficient.
        u, unloading, pc = ref.solve(ref.eigen_force(ep))
        resid = np.einsum("eij,qej->qei",ref.C,unloading-ep)
        delta = -mesh.query(u,points)[:,2]*1000   # elevation positive upward
        delta = gaussian_filter1d(delta,WANDER/(x[1]-x[0]),mode="nearest")
        results.append(np.interp(X,x,delta))
        checks.append(dict(temp_c=T,loaded_equilibrium=check["equilibrium"],
                           unloaded_equilibrium=pc["equilibrium"],
                           loaded_energy_error=check["work_energy"],unloaded_energy_error=pc["work_energy"],
                           maximum_tensor_norm=float(tensor_norm(ep).max()),
                           minimum_weighted_dissipation=float(np.min(np.sum(ep*stress,axis=-1)))))
        if save_fields:
            fields.append((u,ep,resid,stress))
        del op
    return results, checks, fields

def truck_run(params,output,refine=False):
    mesh = truck_mesh(refine=refine)
    f = truck_load(mesh)
    ks, checks = [], []
    fields_path = output/"fields"
    fields_path.mkdir(exist_ok=True)
    np.savez_compressed(fields_path/"mesh.npz",nodes=mesh.nodes,elements=mesh.elements,
                        element_layer=mesh.layer,gauss_coordinates=mesh.q,fixed_dofs=mesh.fixed)
    for (lane,station),p in params.items():
        if lane!="Inside":
            continue
        k,c,fields = kernels(mesh,f,p,save_fields=True)
        print("3D truck solves at",station,flush=True)
        ks.append(k)
        checks.extend({**q,"station":station} for q in c)
        u,ep,res,stress = map(np.array,zip(*fields))
        # Archive the longitudinal mid-cut and adjacent cells. Full volumes
        # can be regenerated by rerunning these solves with the same inputs.
        sel = abs(mesh.centers[:,1])<.18
        np.savez_compressed(fields_path/f"{station}.npz",temperatures_c=LEVELS,
                            permanent_displacement_m=u.astype(np.float32),element_index=np.flatnonzero(sel),
                            permanent_strain=ep[:,:,sel].astype(np.float32),
                            residual_stress_pa=res[:,:,sel].astype(np.float32),
                            loading_stress_pa=stress[:,:,sel].astype(np.float32))
    np.savez_compressed(output/"truck_kernels.npz",station=np.arange(7650,8001,50),x_m=X,
                        temperatures_c=LEVELS,elevation_mm=np.asarray(ks))
    # Probe sensitivities on independently refined and enlarged geometry.
    p = params[("Inside",7800)]
    base = np.asarray(ks[3])
    sensitivity = {}
    from data import remove_datum as register
    from data import X as observation_x
    def remove_datum(curves):
        return register(np.array([np.interp(observation_x,X,z) for z in curves]))
    tests = [("directional_xz_refinement",dict(refine="xz2" if refine else "xz")),
             ("domain_expansion",dict(refine=refine,extent=20.))]
    for name, kwargs in tests:
        probe = truck_mesh(**kwargs)
        result,_,_ = kernels(probe,truck_load(probe),p)
        a,b = remove_datum(base),remove_datum(np.array(result))
        sensitivity[name] = (np.linalg.norm(a-b,axis=1)/np.linalg.norm(b,axis=1)).tolist()
        del probe
    import json
    (output/"numerics.json").write_text(json.dumps(dict(patch=self_checks(),nel=mesh.nel,ndof=mesh.nd,
            load_integral_n_m=float(f.sum()),mesh_refinement=refine,kernels=checks,sensitivity=sensitivity),indent=2))
    return np.asarray(ks), checks
