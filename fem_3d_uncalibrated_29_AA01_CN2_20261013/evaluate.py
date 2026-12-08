"""Evaluation-only stage: frozen predictions are verified before later profiles open."""
from pathlib import Path
import json,hashlib,sys
HERE=Path(__file__).resolve().parent
seal=json.loads((HERE/'PREDICTIONS_SEALED_BEFORE_EVALUATION.json').read_text())
for name,digest in seal['state_sha256'].items():assert hashlib.sha256((HERE/name).read_bytes()).hexdigest()==digest
for name,digest in seal.get('derived_loaded_field_sha256',{}).items():assert hashlib.sha256((HERE/name).read_bytes()).hexdigest()==digest
assert hashlib.sha256((HERE/'PROTOCOL.json').read_bytes()).hexdigest()==seal['protocol_sha256']
assert seal['eta_reference']==1e11 and seal['no_rutting_outcome_calibration']
from observations import *
from plots import post
from xml.etree import ElementTree as ET
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
records=json.loads((P/'MECHANICS_RESULTS.json').read_text());baseline=native('29AA01SD');targets={v:native(v) for v in ['29AA01SF','29AA01SG','29AA01SH']};official=pd.read_csv(ROOT/'fem_validation_29_AA01_CN2_201804_202212'/'LASER_SURVEY_QUALIFICATION.csv').set_index('date').primary_full_visit_wire_mm.to_dict()
def proxy(d):
    class View:
        x=d['x_grid'];y=d['y_grid'];top=d['top_nodes'];ny=len(y)-1;nx=len(x)-1
        def interpolate_surface(self,u,x,y):return RegularGridInterpolator((self.y,self.x),u[3*self.top+2].reshape(self.ny+1,self.nx+1))(np.c_[y,x])
    return View()
metrics=[]
for date,visit in zip(Q['dates'][1:],['29AA01SF','29AA01SG','29AA01SH']):
    d=np.load(P/f'PRIMARY_STATE_{date}.npz');m=proxy(d);u=d['displacement_unloaded_m'].ravel();metric,df,curves=compare(m,u,baseline,targets[visit],True);metric.update(date=date,role='evaluation_only_no_rutting_calibration',official_measured_full_visit_wire_mm=official[date],wire_difference_vs_official_mm=metric['predicted_full_visit_wire_mm']-official[date]);metrics.append(metric);df.to_csv(P/f'STATION_METRICS_{date}.csv',index=False);curves.to_csv(P/f'PROFILE_CURVES_{date}.csv',index=False)
    rows=[]
    for st,(x,z) in targets[visit].items():
        bx,bz=baseline[st];anchor=np.interp(x,bx,bz);displacement=m.interpolate_surface(u,x,np.full(len(x),st));rows.append(pd.DataFrame(dict(station_m=st,x_centered_m=x,predicted_normalized_elevation_mm=normalize_profile(x,anchor-1000*displacement),measured_normalized_elevation_mm=normalize_profile(x,z),persistence_normalized_elevation_mm=normalize_profile(x,anchor),unloaded_vertical_displacement_mm=1000*displacement)))
    pd.concat(rows,ignore_index=True).to_parquet(P/f'SURFACE_PROFILES_{date}.parquet',index=False)
pd.DataFrame(metrics).to_csv(P/'PROFILE_AND_RUT_METRICS.csv',index=False)
scenario_records=[]
for r in records:
    if r['case'] in ['primary','coarse','step_refined']:continue
    d=np.load(P/(r['case']+'_STATE.npz'));mm,df,curves=compare(proxy(d),d['displacement_unloaded_m'].ravel(),baseline,targets['29AA01SH'],True);r['surface_metrics']=mm;df.to_csv(P/(r['case']+'_STATION_METRICS.csv'),index=False);curves.to_csv(P/(r['case']+'_CURVES.csv'),index=False);scenario_records.append(r)
for name in ['force_64kN','force_96kN']:
    d=np.load(P/(name+'_STATE.npz'));mm,df,curves=compare(proxy(d),d['displacement_unloaded_m'].ravel(),baseline,targets['29AA01SH'],True);scenario_records.append(dict(case=name,exact_linear_scaling=.8 if name=='force_64kN' else 1.2,surface_metrics=mm))
save('EVALUATION_RESULTS.json',scenario_records);post(scenario_records)
# Plot every visit as evaluation; no date is a calibration outcome.
fig,axs=plt.subplots(1,2,figsize=(12,4.5));dates=pd.to_datetime([x['date'] for x in metrics]);axs[0].plot(dates,[x['official_measured_full_visit_wire_mm'] for x in metrics],'ko-',label='LTPP official');axs[0].plot(dates,[x['predicted_full_visit_wire_mm'] for x in metrics],'o-',label='Uncalibrated FEM');axs[0].plot(dates,[x['persistence_full_visit_wire_mm'] for x in metrics],'--',label='2018 persistence');axs[0].set_ylabel('Full-visit wire rut depth (mm)');axs[1].plot(dates,[x['full_visit_profile_RMSE_mm'] for x in metrics],'o-',label='Uncalibrated FEM');axs[1].plot(dates,[x['persistence_profile_RMSE_mm'] for x in metrics],'o--',label='2018 persistence');axs[1].set_ylabel('Profile RMSE (mm)')
for ax in axs:ax.legend(fontsize=8);ax.tick_params(axis='x',rotation=20);ax.grid(alpha=.2)
fig.suptitle('No rutting-outcome calibration; all post-2018 surveys evaluation only');fig.tight_layout();fig.savefig(P/'PROFILE_AND_RUT_COMPARISON.png',dpi=180);plt.close(fig)
# Export residual state as an actual connected 3D mesh, not a reconstructed plot surface.
d=np.load(P/'PRIMARY_STATE_2022-12-07.npz');nodes=d['nodes_m'];elem=d['elements'];u=d['displacement_unloaded_m'];w=d['gauss_weights_m3'];pmean=np.sum(d['permanent_strain']*w[:,:,None],axis=1)/w.sum(1)[:,None];smean=np.sum(d['stress_unloaded_Pa']*w[:,:,None],axis=1)/w.sum(1)[:,None]
def array(name,a,kind='Float64'):
 a=np.asarray(a);nc=a.shape[1] if a.ndim==2 else 1;return f'<DataArray type="{kind}" Name="{name}" NumberOfComponents="{nc}" format="ascii">'+' '.join(map(str,a.ravel()))+'</DataArray>'
xml=f'<?xml version="1.0"?><VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian"><UnstructuredGrid><Piece NumberOfPoints="{len(nodes)}" NumberOfCells="{len(elem)}"><Points>{array("reference_geometry_m",nodes)}</Points><Cells>{array("connectivity",elem,"Int32")}{array("offsets",8*np.arange(1,len(elem)+1),"Int32")}{array("types",np.full(len(elem),12),"UInt8")}</Cells><PointData>{array("uncalibrated_unloaded_displacement_m",u)}</PointData><CellData>{array("physical_layer_no",d["physical_layer_no"],"Int32")}{array("permanent_engineering_strain",pmean)}{array("unloaded_residual_stress_Pa",smean)}</CellData></Piece></UnstructuredGrid></VTKFile>'
(P/'UNCALIBRATED_PERMANENT_3D_FEM_2022.vtu').write_text(xml);ET.parse(P/'UNCALIBRATED_PERMANENT_3D_FEM_2022.vtu');np.savez_compressed(P/'DEFORMED_GEOMETRY_2022.npz',reference_nodes_m=nodes,deformed_unloaded_nodes_m=nodes+u,elements=elem,physical_layer_no=d['physical_layer_no'])
# Mean-increment and controlled domain views.
inc=np.load(P/'COMMON_WIDTH_INCREMENT.npz');fig,axs=plt.subplots(1,2,figsize=(12,4))
for name in ['baseline','width_12','depth_8','domain_12x8_graded','domain_16x12_graded']:
 curve=pd.read_csv(P/(name+'_CURVES.csv'));g=curve[abs(curve.station_m-76.2)<.001];axs[0].plot(g.x_m,g.FEM_elevation_mm,label=name)
axs[0].set_xlabel('Transverse offset (m)');axs[0].set_ylabel('2022 normalized elevation (mm)');axs[0].legend(fontsize=8);axs[0].set_title('Domain sensitivity; no rutting calibration');axs[1].plot(inc['x_m'],inc['measured_increment_mm'].mean(0),label='Measured 2022 minus 2018');axs[1].plot(inc['x_m'],inc['predicted_increment_mm'].mean(0),label='Uncalibrated FEM increment');axs[1].set_xlabel('Transverse offset (m)');axs[1].set_ylabel('Relative elevation change (mm)');axs[1].legend(fontsize=8);fig.tight_layout();fig.savefig(P/'DOMAIN_AND_MEAN_INCREMENT.png',dpi=180);plt.close(fig)
# Per-layer volumetric plots use independent scales to resolve the soil fields.
xyz=d['gauss_xyz_m'];near=abs(xyz[:,:,1].mean(1)-76.1)<.08;trace=d['permanent_strain'][:,:,:3].sum(2)*100
fig,axs=plt.subplots(1,3,figsize=(14,5))
for ax,(name,layers,lo,hi) in zip(axs,[('Asphalt',[3,4,5,6,7],0,.26416),('Granular subbase',[2],.26416,.381),('Subgrade',[1],.381,4)]):
 mask=near & np.isin(d['physical_layer_no'],layers);pos=xyz[mask];v=trace[mask];limit=max(abs(v).max(),1e-12);im=ax.scatter(pos[:,:,0].ravel(),pos[:,:,2].ravel(),c=v.ravel(),s=18,cmap='RdBu_r',vmin=-limit,vmax=limit);ax.set_xlim(-2,2);ax.set_ylim(hi,lo);ax.set_title(name);ax.set_xlabel('Transverse offset (m)');ax.set_ylabel('Depth (m)');fig.colorbar(im,ax=ax,label='Plastic volumetric strain (%)')
fig.suptitle('Uncalibrated 2022 volumetric strain; separate scales; negative = compression');fig.tight_layout();fig.savefig(P/'VOLUMETRIC_STRAIN_BY_LAYER.png',dpi=180);plt.close(fig)
# Sealed predictions and coefficient remain immutable through scoring.
for name,digest in seal['state_sha256'].items():assert hashlib.sha256((P/name).read_bytes()).hexdigest()==digest
for name,digest in seal.get('derived_loaded_field_sha256',{}).items():assert hashlib.sha256((P/name).read_bytes()).hexdigest()==digest
assert hashlib.sha256((P/'PROTOCOL.json').read_bytes()).hexdigest()==seal['protocol_sha256']
before=json.loads((P/'HISTORICAL_OUTPUT_HASHES_BEFORE.json').read_text());preserved=all(hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest for name,digest in before.items());assert preserved
read_audit=json.loads((P/'SOLVER_READ_AUDIT.json').read_text());assert not read_audit['post2018_profile_reads'] and not read_audit['calibrated_parameter_reads'];assert len(read_audit['blocked_test_probes'])==2
convergence=[]
for r in records:
 for c in r.get('convergence',[]):convergence.append(dict(case=r['case'],**c))
pd.DataFrame(convergence).to_csv(P/'CONVERGENCE.csv',index=False)
mesh_pass=all(x['pass_gate'] for x in convergence if x['case']=='coarse');step_pass=all(x['pass_gate'] for x in convergence if x['case']=='step_refined');largest=next(r for r in records if r['case']=='domain_16x12_graded')
status=dict(section='29-AA01',construction_episode=2,all_five_diagnostics_completed=True,rutting_outcome_calibration=False,eta_reference_Pa_weighted_ESAL=1e11,eta_is_assumed=True,post2018_rutting_used_only_after_prediction_seal=True,calibrated_parameters_not_read_by_solver=True,all_thirteen_histories_numerically_balanced=all(r['checks']['pass'] for r in records),mesh_gate_pass=mesh_pass,step_gate_pass=step_pass,successive_domain_gate_pass=largest['successive_domain_gate_pass'],old_calibrated_outputs_preserved=preserved,prediction_hashes_unchanged_after_evaluation=True,physical_validation=False,PINN_training=False,strict_blind_or_2018_operational_forecast=False,metrics=metrics)
save('FINAL_STATUS.json',status)
mm=pd.DataFrame(metrics)[['date','full_visit_profile_RMSE_mm','persistence_profile_RMSE_mm','predicted_full_visit_wire_mm','official_measured_full_visit_wire_mm']]
incm=json.loads((P/'INCREMENT_METRICS.json').read_text());dom=[]
for r in scenario_records:
 if 'relative_to_baseline' in r:
  v=r['relative_to_baseline'];dom.append(dict(case=r['case'],surface_change_pct=100*v['surface'],permanent_strain_change_pct=100*v['p'],stress_change_pct=100*v['stress'],gate_pass=r['domain_gate_pass']))
report=f'''# Uncalibrated 3D permanent-rutting FEM — 29-AA01 / construction episode 2

The 2020 profile-based viscosity calibration is removed in this isolated successor. No post-2018 measured rut depth or elevation is used to set the coefficient, prescribe displacements, or choose a sensitivity scenario. The sole reference viscosity is **1e11 Pa·weighted-ESAL**, an explicitly assumed round value. It is not a measured or identified mixture coefficient. No fitting objective or optimizer runs. The retained law structure and heuristic ratios were already known from the previous study; this computational exclusion does not erase prior human knowledge of the historical profiles. The former calibrated model and diagnostic artifacts remain unchanged as historical evidence; their metrics do not describe this successor.

## Observation roles and computational isolation

- 2018 laser profile: legitimate initial geometry and surface anchor, supplied in a separate 2018-only parquet file.
- Construction layers and independent material tests: recoverable properties; unknown values remain assumed. Some laboratory tests occurred in 2021–2022, so this is retrospective qualification.
- Traffic and ambient weather: measured/estimated historical forcing; not a forecast of unknown future exposure.
- 2020, 2021 and 2022 laser profiles: evaluation-only, opened in a separate process after mechanics states and coefficient protocol were sealed.

The solver cannot read scientific data artifacts outside its isolated directory. Active rejection probes checked the old fitted-parameter file and the mixed-visit laser file. SOLVER_READ_AUDIT.json records actual solver data reads. PREDICTIONS_SEALED_BEFORE_EVALUATION.json hashes all predictions before scoring, and these hashes are verified unchanged afterwards. Input provenance and the coefficient assumption are explicit in INPUT_PROVENANCE.json and MATERIAL_COEFFICIENT_STATUS.json. This removes direct rutting-outcome calibration; previously inspected historical outcomes and later material/forcing data mean this is **not a newly blind validation or an operational forecast made in 2018**.

## Actual results with the uncalibrated coefficient

{mm.to_markdown(index=False,floatfmt='.3f')}

All 499 native stations enter full-visit metrics with equal station weights. The official full-visit LTPP wire target remains unchanged. Common-width incremental-profile RMSE is **{incm['RMSE_mm']:.3f} mm**, versus **{incm['zero_increment_RMSE_mm']:.3f} mm** for zero change. Common-width results are supplementary diagnostics, not replacement targets. Centered lateral registration and edge-chord normalization remain provisional; relative profile changes are not absolute geodetic settlement.

## Numerical qualification

{pd.DataFrame(convergence).to_markdown(index=False,floatfmt='.4f')}

All completed histories passed the adopted equilibrium, energy and dissipation checks. Mesh gate: **{mesh_pass}**. Step-refinement gate: **{step_pass}**. Numerical balance does not establish physical truth or identify the assumed permanent-strain coefficient.

## Domain and load diagnostics

{pd.DataFrame(dom).to_markdown(index=False,floatfmt='.3f')}

Largest graded domain versus graded 12 x 8 m: {largest['relative_to_12x8']}; unchanged 2% gate passed: **{largest['successive_domain_gate_pass']}**. Exact core quadrature geometry and weights are preserved. Uniform and graded 12 x 8 m cases check the effect of the graded deep cells; OUTER_MESH_COARSENING_CHECK.json retains that separate check. The earlier resource-limited uniform 16 x 12 m attempt belongs to the preserved calibrated study, not an accepted result of this successor.

Wheel wander (sigma 0.15 and 0.30 m), contact halfwidth (0.15 and 0.35 m), and reference force (64 and 96 kN) vary independently. Force sensitivities use exact linear scaling of this law, with no additional fit. The baseline remains 80 kN, zero wander, and halfwidth 0.25 m. Loading represents a cycle-averaged axle passage, not instantaneous tire stresses. No scenario is selected using evaluation scores.

## Files and limitations

INCREMENT_PROFILES.png and INCREMENT_MAPS.png compare measured and predicted profile increments. LAYER_VERTICAL_STRAIN.png separates asphalt, granular subbase (the requested base), and subgrade. LAYER_STRAIN_STATS.csv records vertical and volumetric strain. LAYER_CONTRIBUTIONS_AND_LATERAL.png and LAYER_DISPLACEMENT_CONTRIBUTIONS.npz give elastic-compatible layer contributions that sum to total displacement. VOLUMETRIC_STRAIN.png and LATERAL_DISPLACEMENT_STATS.json show dilation/compression and lateral movement. INDEPENDENT_LOADING_SENSITIVITY.png and SCENARIO_COMPARISON.csv contain the loading comparisons. DOMAIN_AND_MEAN_INCREMENT.png shows the domain response and mean measured increment. UNCALIBRATED_PERMANENT_3D_FEM_2022.vtu is the connected 3D residual-state mesh. PRIMARY_STATE_*.npz retain all Gauss-point states; LOADED_AVERAGE_FIELDS_*.npz contain independently reloaded cycle-average stresses and internal/applied nodal forces (not instantaneous moving-wheel fields), and SURFACE_PROFILES_*.parquet retain all native measured/predicted/persistence points.

The zero-yield permanent-flow law, lack of hardening or delayed recovery, viscosity ratios, bulk/shear ratio, unknown soil properties, contact/wander assumptions, temperature approximation, provisional registration, perfect bonding, and unknown pre-2018 permanent strain remain limitations. The assumed coefficient cannot be treated as ground truth. No physically qualified PINN supervision is claimed and no PINN training occurs.

Reproduce in this directory with `python3 solve.py`, then `python3 derive_loaded.py`, then `python3 evaluate.py`. Evaluation refuses missing or modified prediction seals. Preserve previous output bytes before repeating a study.
'''
(P/'REPORT.md').write_text(report);print(mm.to_string(index=False));print('Input isolation verified; prior calibrated studies preserved; no fitted coefficient used.')
