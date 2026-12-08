from run import native,compare,normalize_profile,wire_reference_depths
from permanent import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from xml.etree import ElementTree as ET
def main():
    result=json.loads((P/'RESULT.json').read_text());metrics=pd.read_csv(P/'PROFILE_AND_RUT_METRICS.csv');baseline=native('29AA01SD');all_output=[]
    for date,visit in zip(Q['dates'][1:],['29AA01SF','29AA01SG','29AA01SH']):
        state=np.load(P/f'PRIMARY_STATE_{date}.npz');xgrid=state['x_grid'];ygrid=state['y_grid'];top=state['top_nodes'];uz=state['displacement_unloaded_m'][top,2].reshape(len(ygrid),len(xgrid));interp=RegularGridInterpolator((ygrid,xgrid),uz);target=native(visit);rows=[]
        for st,(x,z) in target.items():
            bx,bz=baseline[st];anchor=np.interp(x,bx,bz);disp=interp(np.c_[np.full(len(x),st),x]);raw_prediction=anchor-1000*disp;pred=normalize_profile(x,raw_prediction);truth=normalize_profile(x,z);persist=normalize_profile(x,anchor);rows.append(pd.DataFrame(dict(station_m=st,x_centered_m=x,predicted_elevation_reference_mm=raw_prediction,predicted_normalized_elevation_mm=pred,measured_normalized_elevation_mm=truth,persistence_normalized_elevation_mm=persist,unloaded_vertical_displacement_mm=1000*disp)))
        full=pd.concat(rows,ignore_index=True);full.to_parquet(P/f'SURFACE_PROFILES_{date}.parquet',index=False);all_output.append(dict(date=date,points=len(full),stations=full.station_m.nunique()))
    state=np.load(P/f'PRIMARY_STATE_{Q["dates"][-1]}.npz');nodes=state['nodes_m'];elements=state['elements'];u=state['displacement_unloaded_m'];w=state['gauss_weights_m3'];stress=np.einsum('eqi,eq->ei',state['stress_unloaded_Pa'],w)/w.sum(axis=1)[:,None];pstrain=np.einsum('eqi,eq->ei',state['permanent_strain'],w)/w.sum(axis=1)[:,None]
    def array(name,a,kind='Float64'):
        a=np.asarray(a);nc=a.shape[1] if a.ndim==2 else 1;return f'<DataArray type="{kind}" Name="{name}" NumberOfComponents="{nc}" format="ascii">'+ ' '.join(map(str,a.ravel()))+'</DataArray>'
    xml=f'<?xml version="1.0"?><VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian"><UnstructuredGrid><Piece NumberOfPoints="{len(nodes)}" NumberOfCells="{len(elements)}"><Points>{array("reference_geometry_m",nodes)}</Points><Cells>{array("connectivity",elements,"Int32")}{array("offsets",8*np.arange(1,len(elements)+1),"Int32")}{array("types",np.full(len(elements),12),"UInt8")}</Cells><PointData>{array("permanent_unloaded_displacement_m",u)}{array("vertical_residual_displacement_mm",1000*u[:,2])}</PointData><CellData>{array("physical_layer_no",state["physical_layer_no"],"Int32")}{array("permanent_engineering_strain",pstrain)}{array("unloaded_residual_stress_Pa",stress)}</CellData></Piece></UnstructuredGrid></VTKFile>'
    (P/'PERMANENT_3D_FEM_2022.vtu').write_text(xml);ET.parse(P/'PERMANENT_3D_FEM_2022.vtu');np.savez_compressed(P/'DEFORMED_GEOMETRY_2022.npz',reference_nodes_m=nodes,deformed_unloaded_nodes_m=nodes+u,elements=elements,physical_layer_no=state['physical_layer_no'])
    curves=pd.read_csv(P/f'PROFILE_CURVES_{Q["dates"][-1]}.csv');stations=curves.station_m.unique();fig,axes=plt.subplots(2,3,figsize=(13,7),sharex=True,sharey=True)
    # Fixed stations, selected before viewing outcomes; all stations enter numerical metrics.
    for ax,st in zip(axes.ravel(),stations[:6]):
        g=curves[curves.station_m==st].sort_values('x_m');ax.plot(g.x_m,g.measured_elevation_mm,'k',lw=1.3,label='LTPP 2022');ax.plot(g.x_m,g.FEM_elevation_mm,color='#0072B2',lw=1.5,label='Permanent FEM');ax.plot(g.x_m,g.persistence_elevation_mm,'--',color='#888888',lw=1,label='2018 persistence');ax.set_title(f'Station {st:.2f} m');ax.grid(alpha=.2);ax.set_xlabel('Provisional centered offset (m)');ax.set_ylabel('Normalized elevation (mm)')
    axes.ravel()[0].legend(fontsize=8);fig.suptitle('29-AA01 / CN2 | December 2022 surface profiles\n2020-only conditional calibration; centered survey crops; all499 stations scored',fontsize=12);fig.tight_layout(rect=(0,0,1,.92));fig.savefig(P/'MEASURED_VS_FEM_PROFILES_2022.png',dpi=170);plt.close(fig)
    dates=pd.to_datetime(metrics.date);fig,axes=plt.subplots(1,2,figsize=(12,4.5));axes[0].plot(dates,metrics.official_measured_full_visit_wire_mm,'ko-',label='LTPP official point-index target');axes[0].plot(dates,metrics.predicted_full_visit_wire_mm,'o-',color='#0072B2',label='Permanent FEM, native full-visit wire');axes[0].plot(dates,metrics.recomputed_measured_full_visit_wire_mm,'s--',color='#D55E00',label='LTPP profile, same wire operator');axes[0].plot(dates,metrics.persistence_full_visit_wire_mm,'--',color='#888888',label='2018 persistence');axes[0].set_ylabel('Maximum of mean wheelpath depths (mm)');axes[0].set_title('Full-visit station-first rut depth');axes[0].legend(fontsize=7);axes[1].plot(dates,metrics.full_visit_profile_RMSE_mm,'o-',label='Permanent FEM');axes[1].plot(dates,metrics.persistence_profile_RMSE_mm,'o--',label='2018 persistence');axes[1].set_ylabel('Native-point profile RMSE (mm)');axes[1].set_title('Equal station weighting, all499 profiles');axes[1].legend(fontsize=8)
    for ax in axes:ax.grid(alpha=.2);ax.tick_params(axis='x',rotation=20)
    fig.suptitle('2020 calibration | 2021 and2022 excluded from fit; historical hindcast',fontsize=12);fig.tight_layout();fig.savefig(P/'PROFILE_AND_RUT_COMPARISON.png',dpi=170);plt.close(fig)
    x=state['x_grid'];y=state['y_grid'];uz=1000*state['displacement_unloaded_m'][state['top_nodes'],2].reshape(len(y),len(x));mask=np.abs(x)<=1.8;xx,yy=np.meshgrid(x[mask],y);fig=plt.figure(figsize=(12,6));ax=fig.add_subplot(111,projection='3d');sf=ax.plot_surface(xx,yy,uz[:,mask],cmap='viridis',linewidth=.1,edgecolor=(0,0,0,.1));ax.set_xlabel('Across road (m)');ax.set_ylabel('Road station (m)');ax.set_zlabel('Unloaded residual settlement (mm; down positive)');ax.view_init(24,-55);fig.colorbar(sf,ax=ax,shrink=.55,label='Unloaded vertical displacement (mm)');fig.suptitle('3D permanent FEM | 2018–2022 accumulated unloaded displacement\nConditional homogenized loading / viscosity; includes common settlement, not just rut depth');fig.tight_layout();fig.savefig(P/'PERMANENT_DISPLACEMENT_3D_2022.png',dpi=170);plt.close(fig)
    view=metrics[['date','role','full_visit_profile_RMSE_mm','persistence_profile_RMSE_mm','predicted_full_visit_wire_mm','official_measured_full_visit_wire_mm','wire_difference_vs_official_mm']].copy();view.columns=['Survey','Role','Profile RMSE mm','Persistence RMSE mm','FEM wire mm','LTPP official wire mm','FEM minus LTPP mm'];table=view.to_markdown(index=False,floatfmt='.3f');convergence=pd.read_csv(P/'CONVERGENCE.csv');gates=convergence.to_markdown(index=False,floatfmt='.4f')
    report=f'''# Permanent 3D FEM and LTPP surface comparison

**Section: Missouri29-AA01, construction episode2. Window: April2018–December2022.** The permanent extension has been run on the connected seven-layer3D body. It evolves six-component permanent strain, solves coupled equilibrium at each traffic-exposure increment and unloads at every survey. The accumulated state is carried through the whole history. These are3D FEM state updates, not scaled surface shapes or independent slices.

## Does the result represent a surface profile?

Yes. The model's unloaded displacement gives the updated surface geometry. In elevation units,

`predicted_elevation_mm = measured_2018_elevation_mm - 1000 * unloaded_vertical_FEM_displacement_m`.

All three displacement components are saved; DEFORMED_GEOMETRY_2022.npz contains reference and deformed nodes. LTPP records normalized transverse elevation rather than absolute geodetic settlement. For comparison, the2018 profile is interpolated to each target visit's native offsets, then the predicted and observed profiles are both normalized to their edge reference line. This removes common settlement and tilt. Surface comparison is at reference coordinates under the small-displacement approximation; horizontal advection is not registered separately.

The measured widths differ between surveys. We retain the provisional centered-crop mapping and extend2018 edge values into later wider crops. This is an explicit registration/edge assumption; no alignment was fitted to later outcomes. The output is therefore a conditional modelled profile, not recovered ground truth.

## Actual differences from LTPP

{table}

Profile RMSE uses every native target elevation point with equal station weighting over all499 profiles. Persistence keeps the2018 surface unchanged under the same crop/reference mapping. The2020 survey alone enters compatibility calibration;2021 and2022 are excluded from fitting. Historical surfaces had already been audited, so these are not newly blind outcomes. Historical loading and weather after2020 are inputs to the hindcast; no traffic/weather forecast is claimed.

The primary rut target remains station-first: compute each half-lane wire depth at every native station, average each wheelpath over all499 stations, then take the larger wheelpath mean. The official LTPP point-index target and a recomputation from native elevations are reported separately. The inherited wire-operator discrepancy is not silently repaired or turned into measurement uncertainty. Table differences versus official LTPP values include that unresolved operator discrepancy. PROFILE_AND_RUT_METRICS.csv also provides comparison with the same wire operator applied to the actual measured profiles.

## Permanent law and numerical implementation

The law is an assumed isotropic elasto-viscous accumulation model in weighted traffic exposureS:

`sigma = C0 : (epsilon - p)`

`dp_dev/dS = dev(sigma)/(2 eta)` in tensor normal components, with engineering-shear rate `sigma_shear/eta`.

`trace(dp)/dS = mean(sigma)/kappa`, with `kappa = 10 eta`.

The statep is frozen when no traffic exposure advances. Elastic unloading therefore retains residual deformation. This model contains permanent deviatoric flow and volumetric accumulation, with positive dissipation for positive viscosities. It has zero yield threshold, no hardening, no separately calibrated delayed recovery and no specimen-qualified confinement law. It is a phenomenological permanent-rutting hypothesis, not an identified mixture constitutive law. The binder MSCR records were not assigned directly as mixture viscosities.

The reference eta is10^{result['log10_eta']:.6f}Pa·weighted-ESAL. Fixed layer multipliers are1,1,1,3,3,20,100 from top to bottom. These multipliers and the bulk/shear viscosity ratio are assumptions. One scalar eta was selected from at most six bounded2020 fitting evaluations. The bounded optimizer's status is recorded in PARAMETERS_FROZEN_BEFORE_EVALUATION.json; a capped compatibility fit does not identify unique material properties. The coarse-fit coefficient is unchanged on the primary mesh and later dates.

Measured recoverable storage moduli from the previous FEM are retained for four asphalt layers; layer5, lower-layer elastic properties and Poisson ratios remain assumptions. Reference elastic temperature/frequency are fixed, not a full thermoviscoelastic field. Thermal influence on permanent mobility uses daily VWS temperature with an assumed+10C pavement offset, clipping to5–45C and exp(.08*(T-20)). Section annual calculated ESAL totals are spread uniformly over days. The80kN reference axle is averaged spatially over its passage along the152.4m road into two cosine wheelpath strips centered at±0.9m. These are homogenized cycle-averaged loads, not an instantaneous full-length vehicle or resolved moving tire passes. Nonlinear contact/wander, actual axle timing and full measured layer temperature/moisture are not reproduced.

The implicit update uses `1/Kalg = 1/K0 + deltaS/kappa` and `1/Galg = 1/G0 + deltaS/eta`, assembling the actual3D constitutive tangent at each exposure step. B-bar volumetric projection and full deviatoric integration control near-incompressible locking. Reference geometry and discretization are not updated geometrically, so results remain small-strain estimates.

## Verification and unresolved qualification

The analytic shear-compliance identity, constant-stress volumetric relation, affine/rigid/assembled patch checks, B-bar affine checks, equilibrium, reactions, discrete energy accounting and nonnegative dissipation were checked. All accepted trajectories carry permanent state and unload before surface extraction. The primary mesh has{result['primary_mesh']['elements']:,} elements and{result['primary_mesh']['DOF']:,} displacement DOFs. Its circular-load predecessor had passed a2% mesh comparison but failed its domain-size diagnostic; that previous failure remains preserved and does not qualify this permanent extension.

{gates}

The unchanged2% gates concern native FEM displacement grids and internal norms. Failed gates remain failed. Surface comparison, positive dissipation and a reasonable rut depth do not validate internal stresses or identify layerwise permanent properties. The domain test also changes far-field vertical spacing, so it is a sensitivity diagnostic rather than a pure boundary-only proof. No PINN was trained and no synthetic fields are certified as physical truth.

## Deliverables

PERMANENT_3D_FEM_2022.vtu contains the3D mesh, unloaded nodal displacement, permanent strain and residual stress. PRIMARY_STATE_*.npz retain full Gauss-point states at2020,2021 and2022. SURFACE_PROFILES_*.parquet contain every native target offset with FEM, measured and persistence profiles plus unloaded displacement. PROFILE_CURVES_*.csv support fixed-station plots; all499 stations enter the numerical scores. DAILY_EXPOSURE.csv records every traffic/thermal assumption. Parameters and predicted states were sealed before later outcome access in this run. The original elastic FEM and audit files are unchanged.

Reproduce with `PYTHONPATH=.. python3 run.py` and `PYTHONPATH=.. python3 export.py` from this folder. Preserve the original protocol and all failed checks. The current model can generate surface profiles, but physical permanent-rutting validation requires independent mixture load/rest/confinement evidence and better geometry/loading qualification. [FHWA's permanent-deformation testing description](https://www.fhwa.dot.gov/publications/research/infrastructure/pavements/21093/21093.pdf) illustrates why load duration, rest, stress and temperature must be qualified rather than inferred from a surface fit.
'''
    (P/'REPORT.md').write_text(report);save('SURFACE_EXPORT_INVENTORY.json',all_output);print('Permanent FEM, native surface profiles, comparison figures and report exported')
if __name__=='__main__':main()
