"""Station-varying retrospective FWD-to-profile FEM for Vermont GPS-1."""
from pathlib import Path
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import sys
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
AUDIT = ROOT / 'fem_validation_20261013'
sys.path.insert(0, str(ROOT / '02 - First test'))
from src.fem.axisymmetric import ElasticLayer, make_axisymmetric_mesh, isotropic_axisymmetric_matrix
from src.fem.axisymmetric import element_dofs, _surface_load_vector
sys.path.insert(0, str(ROOT / 'conditional_fem_pinn_20261103'))
from fem import solve as transverse

def basin_grid(radii, spacing, extent):
    layers = [ElasticLayer(n, h, 1e6, nu) for n,h,nu in
              zip(['asphalt','base','subgrade'], [.2159,.65532,extent-.87122], [.30,.35,.40])]
    mesh = make_axisymmetric_mesh(layers, radius_m=extent, fine_radius_m=1.6,
        radial_size_m=spacing, radial_growth=1.17, elements_per_layer=[8,10,36],
        required_radii_m=np.r_[radii,.15])
    nodes = mesh.nodes
    conn = mesh.elements
    dofs = np.array([element_dofs(e) for e in conn])
    r, z = nodes[conn,0], nodes[conn,1]
    dr, dz = r[:,1]-r[:,0], z[:,3]-z[:,0]
    matrices = np.array([isotropic_axisymmetric_matrix(1e6, l.poisson_ratio) for l in layers])
    ke = np.zeros((len(conn),8,8))
    for x in [-1/np.sqrt(3),1/np.sqrt(3)]:
        for y in [-1/np.sqrt(3),1/np.sqrt(3)]:
            n = np.array([(1-x)*(1-y),(1+x)*(1-y),(1+x)*(1+y),(1-x)*(1+y)])/4
            dx = np.array([-(1-y),1-y,1+y,-(1+y)])/2/dr[:,None]
            dy = np.array([-(1-x),-(1+x),1+x,1-x])/2/dz[:,None]
            rr = r@n
            b = np.zeros((len(conn),4,8))
            b[:,0,::2],b[:,1,1::2],b[:,2,::2] = dx,dy,n/rr[:,None]
            b[:,3,::2],b[:,3,1::2] = dy,dx
            ke += np.einsum('eia,eij,ejb,e->eab',b,matrices[mesh.element_layer],b,
                            2*np.pi*rr*dr*dz/4,optimize=True)
    nd = 2*len(nodes)
    fixed = np.unique(np.r_[2*np.flatnonzero(np.isclose(nodes[:,0],0) |
                    np.isclose(nodes[:,0],extent)), 2*np.flatnonzero(np.isclose(nodes[:,1],extent))+1])
    free = np.setdiff1d(np.arange(nd),fixed)
    parts = []
    for k in range(3):
        mask = mesh.element_layer==k
        d = dofs[mask]
        m = coo_matrix((ke[mask].ravel(),(np.broadcast_to(d[:,:,None],ke[mask].shape).ravel(),
                       np.broadcast_to(d[:,None,:],ke[mask].shape).ravel())),shape=(nd,nd)).tocsr()
        parts.append(m[free][:,free])
    force, _ = _surface_load_vector(mesh,600e3,.15)
    assert np.isclose(force.sum(),600e3*np.pi*.15**2)
    base_ratio, asphalt_ratio = np.meshgrid(np.geomspace(.35,12,15),np.geomspace(1.5,240,29))
    parameters = np.c_[asphalt_ratio.ravel(),base_ratio.ravel(),np.ones(base_ratio.size)]
    curves = []
    worst = 0.
    for e in parameters:
        k = e[0]*parts[0]+e[1]*parts[1]+parts[2]
        u = np.zeros(nd)
        u[free] = spsolve(k,force[free])
        worst = max(worst,np.linalg.norm(k@u[free]-force[free])/np.linalg.norm(force))
        curves.append(np.interp(radii,mesh.radial_coordinates_m,u[2*mesh.top_nodes+1])*1e6)
    assert worst < 1e-8
    return parameters,np.array(curves),worst

def main():
    if (OUT/'FWD_BASIN_FITS.csv').exists() and '--resume' in sys.argv:
        basins = pd.read_csv(OUT/'FWD_BASIN_FITS.csv',parse_dates=['TEST_DATE'])
        grid_difference = residual = fine_residual = float('nan')
    else:
        drops = pd.read_parquet(AUDIT/'FWD_PREPARED_DROPS.parquet')
        sensors = pd.read_csv(AUDIT/'extracts/INDIRECT/MON_DEFL_DEV_SENSORS.csv')
        keys = ['TEST_DATE','POINT_LOC','LANE_NO','CONFIGURATION_NO']
        peaks = [f'PEAK_DEFL_{i}' for i in range(1,8)]
        clean = drops[drops.metadata_join_eligible & drops.RECORD_STATUS.eq('E') &
                      drops.LANE_NO.isin(['F1','F3']) & drops.DROP_HEIGHT.eq(2) &
                      drops.DROP_NO.ge(4) & drops.POINT_LOC.between(0,153)].dropna(subset=peaks).copy()
        clean[peaks] = clean[peaks].mul(600/clean.DROP_LOAD,axis=0)
        basins = clean.groupby(keys)[peaks].median().reset_index()
        basins['temp_C'] = clean.groupby(keys).PVMT_SURF_TEMP.median().to_numpy()
        measured = sensors.pivot(index='CONFIGURATION_NO',columns='SENSOR_NO',values='CENTER_OFFSET')
        radii = np.unique(abs(measured.loc[basins.CONFIGURATION_NO,range(1,8)].to_numpy())/1000)
        parameters,curves,residual = basin_grid(radii,.035,24)
        _,fine,fine_residual = basin_grid(radii,.024,36)
        grid_difference = np.max(np.linalg.norm(curves-fine,axis=1)/np.linalg.norm(fine,axis=1))
        fits = []
        for row in basins.itertuples(index=False):
            observed = np.array([getattr(row,p) for p in peaks])
            offsets = abs(measured.loc[row.CONFIGURATION_NO,range(1,8)].to_numpy(dtype=float))/1000
            response = fine[:,np.searchsorted(radii,offsets)]
            # Relative sensor weights and weak asphalt lab prior stabilize the joint inversion.
            w = 1/np.maximum(observed,25)
            inv_e = ((response*w)@(observed*w))/np.sum((response*w)**2,axis=1)
            models = parameters/inv_e[:,None]
            lab = np.exp(np.interp(row.temp_C if np.isfinite(row.temp_C) else 25,
                                  [5,25,40],np.log([12800,3370,680])))
            error = np.mean(((response*inv_e[:,None]-observed)*w)**2,axis=1)
            penalty = .01*np.log(models[:,0]/lab)**2+.005*np.log(models[:,1]/97.2)**2
            best = np.argmin(error+penalty)
            fits.append([*models[best], np.sqrt(np.mean((response[best]*inv_e[best]-observed)**2))])
        basins[['asphalt_MPa','base_MPa','subgrade_MPa','in_sample_RMSE_um']] = fits
        basins.to_csv(OUT/'FWD_BASIN_FITS.csv',index=False)

    profiles = pd.read_parquet(AUDIT/'NATIVE_TRANSVERSE_PROFILES.parquet')
    traffic = pd.read_csv(ROOT/'conditional_fem_pinn_20261103/traffic_source_001/SOURCE_VALUES.csv')
    esal = traffic.query("physical_id == '50_1002'").set_index('YEAR').KESAL_YEAR*1000
    origin = pd.Timestamp('1994-05-25')
    freeze = pd.Timestamp('1999-11-23')
    x = np.linspace(-1.828995,1.828995,13)
    records = []
    numerical = []
    source = {pd.Timestamp(date): dict(tuple(group.groupby('STATION'))) for date,group in profiles.groupby('SURVEY_DATE')}
    baseline = source[origin]
    cutoff = pd.Timestamp('1994-05-25')
    # Use only stiffness measured up to the baseline; normalize asphalt to 25 C before pooling.
    prior = basins[basins.TEST_DATE.le(cutoff)].copy()
    lab = np.exp(np.interp(prior.temp_C.fillna(25),[5,25,40],np.log([12800,3370,680])))
    prior['asphalt_MPa'] *= 3370/lab
    prior['station_m'] = (prior.POINT_LOC/0.5).round()*0.5
    columns = ['asphalt_MPa','base_MPa','subgrade_MPa']
    local = prior.groupby('station_m')[columns].median()
    local.to_csv(OUT/'BASELINE_STIFFNESS.csv')
    uniform = local.median().to_numpy()
    shapes = {}
    for station in baseline:
        stiffness = np.exp([np.interp(station,local.index,np.log(local[c])) for c in columns])
        for name,moduli in [('spatial',stiffness),('uniform',uniform)]:
            if name == 'uniform' and (name,0) in shapes:
                shapes[name,station] = shapes[name,0]
                continue
            for width,depth,nx,nz in [(14.4,8,72,6),(21.6,12,108,9),(28.8,16,144,12)]:
                sol = transverse(h=.2159,b=.65532,E=moduli,nx_lane=nx,nz_layer=nz,
                                 width=width,depth=depth,N=1e6,T_F=77)
                displacement = -1000*np.interp(x,sol['x'],sol['u'][1:2*len(sol['x']):2])
                numerical.append([name,station,width,depth,sol['residual'],*moduli,*displacement])
            shapes[name,station] = displacement
    pd.DataFrame(numerical,columns=['model','station','width','depth','residual',*columns,
                     *[f'x{i}_mm' for i in range(13)]]).to_csv(OUT/'NUMERICS.csv',index=False)
    def chord(y):
        return y-np.linspace(y[0],y[-1],len(y))
    for day, stations in source.items():
        date = pd.Timestamp(day)
        if date <= origin:
            continue
        cumulative = 0.
        for year in range(origin.year,date.year+1):
            a,b = pd.Timestamp(year,1,1),pd.Timestamp(year+1,1,1)
            cumulative += esal[year]*(min(date,b)-max(origin,a)).days/(b-a).days
        for station,g in stations.items():
            if station not in baseline:
                continue
            first = baseline[station].sort_values('x_m')
            g = g.sort_values('x_m')
            assert np.allclose(g.x_m,x,atol=.001) and np.allclose(first.x_m,x,atol=.001)
            start = chord(first.elevation_mm.to_numpy())
            target = chord(g.elevation_mm.to_numpy())
            scale = (cumulative/1e6)**.4791
            for i,offset in enumerate(x):
                records.append([day,'calibration' if date<=freeze else 'holdout',station,offset,
                    start[i],target[i],chord(shapes['uniform',station])[i]*scale,
                    chord(shapes['spatial',station])[i]*scale])
    pred = pd.DataFrame(records,columns=['date','split','station_m','x_m','origin_mm','observed_mm',
                                        'uniform_raw_mm','spatial_raw_mm'])
    fit = pred[pred.split.eq('calibration')]
    target = fit.observed_mm-fit.origin_mm
    amplitude = max(0,float(fit.uniform_raw_mm@target/(fit.uniform_raw_mm@fit.uniform_raw_mm)))
    for model in ['uniform','spatial']:
        pred[model+'_mm'] = pred.origin_mm+amplitude*pred[model+'_raw_mm']
    pred.to_csv(OUT/'PROFILE_PREDICTIONS.csv',index=False)
    metrics = []
    for split,g in pred.groupby('split'):
        for model in ['origin','uniform','spatial']:
            error = g[model+'_mm']-g.observed_mm
            metrics.append([split,model,g.date.nunique(),len(g),np.sqrt(np.mean(error**2)),np.mean(abs(error))])
    pd.DataFrame(metrics,columns=['split','model','surveys','points','RMSE_mm','MAE_mm']).to_csv(OUT/'METRICS.csv',index=False)
    print(dict(fitted_basins=len(basins),prior_basins=len(prior),amplitude=amplitude,
               grid_difference=grid_difference,max_residual=max(residual,fine_residual)),flush=True)
    print(metrics,flush=True)

if __name__ == '__main__':
    main()
