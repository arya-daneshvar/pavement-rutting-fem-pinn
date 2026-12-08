"""Generate the result-led report from terminal, verified artifacts."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
P=Path(__file__).resolve().parent

def table(df):
 def v(x):return f'{x:.3f}' if isinstance(x,(float,np.floating)) else str(x)
 return '| '+' | '.join(df.columns)+' |\n| '+' | '.join(['---']*len(df.columns))+' |\n'+'\n'.join('| '+' | '.join(v(x) for x in row)+' |' for row in df.itertuples(index=False,name=None))
def link(label,p):return f'[{label}](<{p.resolve()}>)'

def main():
 S=json.loads((P/'NUMERICAL_SELECTION.json').read_text());Q=P/S['qualification'];M=P/'model_001';E=P/'evaluation_001'
 q=json.loads((P/S.get('decision_file',S['qualification']+'/DECISION.json')).read_text());verify=json.loads((E/'VERIFICATION.json').read_text());met=pd.read_csv(E/'METRICS.csv');params=pd.read_csv(M/'PARAMETERS.csv');mats=json.loads((P/'inputs/materials.json').read_text());forcing=json.loads((P/'inputs/FORCING_AUDIT.json').read_text());audits=json.loads((M/'FORCING_AUDIT.json').read_text())
 if not(q.get('progression_pass',q['numerical_pass']) and verify['pass_gate']):raise RuntimeError('report requires terminal passing numerical and artifact verification')
 hold=met[met.split=='evaluation'].set_index('model');ferr=hold.loc['FEM_primary','RMSE_mm'];persist=hold.loc['persistence','RMSE_mm'];linear=hold.loc['linear_ESAL','RMSE_mm'];power=hold.loc['lab_power_ESAL','RMSE_mm']
 conclusion='The FEM improves on all three prespecified scalar controls on this small retrospective temporal panel.' if ferr<min(persist,linear,power) else 'The FEM does not beat every prespecified scalar control; these results do not establish added forecasting value from FEM.'
 stacks=[]
 for c in mats:
  stacks.append(dict(section=c['section'],HMA_mm=1000*sum(l['thickness_m'] for l in c['layers'] if l['type']=='hma'),aggregate_mm=1000*sum(l['thickness_m'] for l in c['layers'] if l['type']=='aggregate'),aggregate_E_MPa=c['unbound']['aggregate']['E_pa']/1e6,subgrade_E_MPa=c['unbound']['subgrade']['E_pa']/1e6,b=c['b'],gamma_per_C=c['gamma_per_c'],test_pit_censor=c['censor_date']))
 primary=[a for a in audits if a['scenario']=='primary'];maxstrain=float(params.primary_checkpoint_max_abs_ep_zz.max());convergence=pd.read_csv(Q/'CONVERGENCE.csv');alg=[row for name in q.get('algebra_qualifications',[S['qualification'],'qualification_004']) for row in json.loads((P/name/'ALGEBRA.json').read_text())]
 maxphysical=max(r['checks'][state]['physical_equilibrium'] for r in alg for state in ['loaded','unloaded']);maxrss=max(r['max_rss_bytes'] for r in alg)/2**30
 selection=pd.read_csv(P/'inputs/selection.csv');sectionmet=pd.read_csv(E/'SECTION_METRICS.csv');sectionmet=sectionmet[(sectionmet.split=='evaluation')&(sectionmet.model=='FEM_primary')][['section','n','MAE_mm','RMSE_mm','bias_mm']]
 sources=[('MnDOT field-monitoring overview','https://www.dot.state.mn.us/mnroad/data/field-monitoring.html'),('MnDOT/University of Minnesota, MN/RC 2009-06, section 5.2.1.2','https://cts-d10resmod-prd.oit.umn.edu/pdf/mn-dot-2009-06.pdf'),('NCHRP 1-37A Appendix GG-1, MnROAD forensic study and permanent-strain framework','https://content.aashtowarepavementme.org/Documents/1-37A/2appendices_GG.pdf'),('FHWA NHI-05-037 Appendix D, mechanistic-empirical permanent deformation','https://www.fhwa.dot.gov/engineering/geotech/pubs/05037/ad.cfm'),('FHWA InfoPave MnROAD data catalog','https://infopave.fhwa.dot.gov/MnRoad/TableData')]
 text=f'''# MnROAD FEM: full method and unconstrained diagnostic fit

17 November 2026. Source: the user-specified `01 - LTPP/MnROAD_Complete_Data/MnROAD_Complete_Data_2026/MnROAD_2026.accdb 2`.

## Result

**This report describes model_001, the unconstrained diagnostic fit. Its calibrated permanent strains violate the small-strain assumption. Read RESULT.md for the bounded follow-up and its limitations.**

A reproducible **conditional mechanistic-empirical finite-element rutting progression model** has been built for cells 16, 17, 18 and 22, retaining their recorded asphalt lifts and base/subgrade stacks. It accumulates a permanent strain state, solves unloaded equilibrium, and predicts six-foot straightedge rut depths. It is not an elastic deflection curve mislabeled as rutting.

Calibration uses 32 surveys through 1996; evaluation uses 18 subsequent surveys at the same eight recorded stations, ending before each section's first test pit/patch. Primary held-period RMSE is **{ferr:.3f} mm**, versus persistence **{persist:.3f} mm**, linear ESAL growth **{linear:.3f} mm**, and a lab-power ESAL control **{power:.3f} mm**. {conclusion}

The progression-relevant loaded source fields and unloaded deformation/straightedge checks pass at all five temperature knots. **Full mechanical-field qualification fails**: some unloaded residual stresses remain above the 2% refinement criterion. Those stress failures are retained, the stress outputs are diagnostic, and no full mechanical teacher is promoted. This is also distinct from identifying a valid permanent-deformation constitutive law or validating internal field mechanics. The principal prediction is anchored to the first measured scalar/side depths and calibrated on earlier rutting; it is **not unanchored new-road validation**. Four neighboring sections share traffic and weather and do not constitute four independent climates or facilities.

![Rutting progression](evaluation_001/PROGRESSION.png)

## Why and how the prior LTPP FEMs were used

The earlier project built FEM displacement/strain/stress fields to provide mechanically constrained teachers and test whether a PINN could approximate them and predict the scalar target `max(mean left wire depth, mean right wire depth)`. Synthetic numerical demonstrations, conditional zero-state predictions, anchored progression and field validation were different experiments. Their results must remain separate.

The executed conditional LTPP FEM/PINN campaign was negative: section-holdout FEM RMSE 7.318 mm and PINN RMSE 8.263 mm, compared with ridge 3.872 mm on the paired evaluation rows. This is failure of that implementation and assumptions, not proof that accurate FEM is impossible. See {link('the owning LTPP final report',P.parent/'conditional_fem_pinn_replay/FINAL_REPORT.md')}.

The later measured-profile campaign established stronger Q9 recoverable-response checks and carried permanent states through synthetic histories, while retaining failed spatial/domain and precision/resource gates. Its key lessons used here are quadratic elements, independent load benchmarks, explicit unloading, native measurement definitions, actual source-key audits, stable strain evaluation, retained low displacement bits, and coefficient freezing before temporal scoring. See {link('the later LTPP campaign',P.parent/'fem_limit_20261108/STAGE6_REPORT.md')}.

MnROAD supplies linked repeated-deformation summaries and E* measurements that were missing or poorly identified for the earlier LTPP route. They support a more informed reduced law, while remaining insufficient for a unique full tensor viscoplastic law. No PINN was trained in this new campaign.

## Data construction and eligibility

The Access source is read-only. The source manifest hashes the actual 840 MB database and selected table exports. The embedded MNR_DD dictionary defines layer numbering from subgrade upward, thicknesses in mm, wheelpath depths in inches, moduli in GPa or psi, and ESAL exposure. The model reverses the layer order for depth and retains the separate asphalt lifts.

The cohort is selected by linked material evidence and repeated observations, not by favorable errors. Cell 20's 1999 microsurfacing episode is excluded because older layers and permanent state survive that intervention. Only paired, nonnegative straightedge observations are used. Dipstick, ALPS and van outputs are retained in raw extracts but never pooled into the target. The source tables used here provide rut summaries, not complete registered transverse profiles.

{table(selection[['section','selected_stations','censor_date','linked_lab_rows','base_assumed']])}

At each survey, first average each wheelpath over the fixed two-station panel, then take the larger mean. Convert inches to mm with 25.4. This preserves the station-first target construction from the prior work, but MnROAD straightedge depths are not asserted identical to LTPP taut-wire depths. Recorded station identifiers are held fixed; physical repeat registration is not independently established.

Daily recorded ESAL sums match all 50 selected survey ESAL totals exactly. This is source reconciliation, not independent proof of traffic measurement accuracy: the survey exposure can itself be derived from the same traffic table. There are {forcing['missing_traffic_calendar_days']} calendar days without recorded daily traffic. They add zero **recorded** exposure; this does not assert observed zero traffic. ESALs are used once, without an extra fourth-power factor.

Weather station readings are combined by a fixed availability priority AW, CR, NW, SE. {forcing['weather_imputed_days']} calendar days, carrying {100*forcing['weather_imputed_ESAL_share']:.2f}% of recorded exposure, use monthly means calculated from calibration-period weather only. The primary pavement-temperature proxy is daily air temperature +10 C. It is not a pavement sensor record. Offsets 0/20 C and a constant-reference case are frozen sensitivity branches. Results depend on this approximation. Across the primary section runs, {100*min(a['temperature_clipped_ESAL_share'] for a in primary):.2f}-{100*max(a['temperature_clipped_ESAL_share'] for a in primary):.2f}% of exposure is clipped to measured E* temperature support, and {100*min(a['outside_repeat_lab_temperature_ESAL_share'] for a in primary):.2f}-{100*max(a['outside_repeat_lab_temperature_ESAL_share'] for a in primary):.2f}% lies outside the repeated-deformation temperature support. The laboratory temperature response is therefore largely an extrapolation in the field proxy, not a qualified low-temperature permanent law.

## FEM and progression law

{table(pd.DataFrame(stacks))}

The mesh is a two-dimensional Q9 plane-strain slice, with bonded interfaces, side rollers and a vertically fixed remote bottom. x is transverse, z positive downward. Two smooth strip tractions have centers +/-0.90 m, full width 0.30 m, mean pressure 700 kPa and peak pressure 1.4 MPa. Thus the applied resultant is 420 kN per metre longitudinal length. The lane is 3.6576 m wide. Strip geometry and pressure are explicit equivalent-load assumptions; the model is not a 3D moving wheel, and there is no measured wander/footprint input.

For each measured laboratory temperature, linked 10 Hz E* magnitudes are treated as effective elastic moduli. Phase is not modeled, so this is not a viscoelastic spectrum. Direct linked unbound test medians are used where available; three aggregate moduli remain assumed at 200 MPa. Poisson ratios are .35 for HMA/aggregate and .40 for subgrade. Lab moduli are not in-situ FWD inversions.

At every material quadrature point in HMA:

`d ep_zz = -c_s max(-epsilon_zz_elastic(x,z,T), 0) exp(gamma_s (T-21.1)) d[(N/10^6)^b_s]`.

Other permanent strain components are zero. The spatial elastic strain comes from the FE load solution. The temperature kernels are linearly interpolated between the five measured laboratory temperature knots; this is an explicit reduced-model definition. Every contribution is retained in the permanent state. Unloading solves the variational equation `K_ref u_p = integral B^T C_ref ep dV` at a fixed 21.1 C reference stiffness. Instantaneous elastic contact displacement is excluded from reported rutting.

The side-depth forecast is `yhat_side(t)=y_side(first)+c_s*[R_side(U_unit(t))-R_side(U_unit(first))]`. This scalar offset does not identify the initial full profile or internal state; applying a nonlinear straightedge operator to an unknown initial surface is not equivalent to simply adding scalar depths. Absolute saved surfaces therefore remain conditional zero-state outputs. Their zero-state clock begins at the first recorded daily exposure on 1994-01-01.

The exact power differences accumulate traffic without resetting N. Source integration splits the compressive-strain interval at its polynomial root; it avoids aliased sampling of the positive-part function. This is a one-way stress/strain-to-permanent-strain model. Residual equilibrium is solved, but accumulated permanent strain does not change the next loaded elastic kernel. Finite deformation, damage, flow feedback, viscoelastic recovery, seasonal frost and abrasive wear are absent. Rest preserves the state because the chosen law advances on recorded ESAL exposure, not because rest behavior was measured.

The repeated-deformation table's `(A,B)` fields are interpreted as a power-law summary for a normalized laboratory response, a declared interpretation consistent with conventional repeated-load models. Absolute A units are not sufficiently documented and are not used to claim absolute field strain calibration. `b_s` is the median eligible SLOPE_B. The temperature slope comes from `log(A 1000^B / resilient_strain_200)` jointly regressed against temperature and log stress. Only its temperature slope is transferred; stress is a nuisance regressor. Cell 22's negative raw slope is clipped to zero under the prespecified nonnegative-temperature candidate. These sparse summaries cannot validate that transfer.

The raw lab comments explicitly include assumed sample IDs/lab blends, and sample dates can disagree with test dates. Tests were conducted after some field visits. They provide retrospective material-linked evidence, not demonstrated inputs available at a 1996 forecast date, nor verified lift-by-lift material identification. Primary forcing lies outside the repeated-deformation laboratory temperature support for {100*min(a['outside_repeat_lab_temperature_ESAL_share'] for a in primary):.1f}-{100*max(a['outside_repeat_lab_temperature_ESAL_share'] for a in primary):.1f}% of recorded exposure. The temperature transfer is therefore materially extrapolative even where E* support exists.

Published MnROAD forensic investigations motivate the primary assumption that permanent deformation is concentrated in HMA and unbound layers remain recoverable for these original cells. They do not prove zero unbound rutting or identify current station/lift contributions. The nominal recorded layer stack is used without outcome-driven rescaling. The six-foot straightedge and consistent manual method are described in [MN/RC 2009-06](https://cts-d10resmod-prd.oit.umn.edu/pdf/mn-dot-2009-06.pdf); the forensic evidence is summarized in [NCHRP Appendix GG-1](https://content.aashtowarepavementme.org/Documents/1-37A/2appendices_GG.pdf).

## Calibration and held-period results

Only one nonnegative section multiplier is fitted per branch using 1994-1996 scalar increments from the first survey. Both wheelpath anchors are measured. The anchor is an observation offset; it does not recover the internal initial permanent state or a measured initial full profile. Coefficients, sources and predictions are hashed before the scoring script opens reserved test depths. Data have been available and inspected historically, so this is a procedural retrospective temporal holdout, not newly blind external validation.

{table(params[['section','b','gamma','primary_c','linear_ESAL_coefficient','lab_power_ESAL_coefficient','primary_checkpoint_max_abs_ep_zz']])}

{table(hold.reset_index()[['model','n','MAE_mm','RMSE_mm','bias_mm','max_abs_error_mm']])}

{table(sectionmet)}

Sensitivity multipliers are independently fitted to the same early observations and frozen before test scoring; they are not confidence intervals and are not chosen by test error. The constant-reference FEM is a scalar multiple of the laboratory-power control, so matching their errors is expected. A single scalar multiplier also absorbs pressure and compliance scale. Surface agreement cannot identify their separate values or validate internal mechanics. Symmetric FE increments preserve the initial left/right offset and do not model asymmetric traffic deterioration.

The largest retained permanent vertical strain magnitude is {100*maxstrain:.2f}%. This is a diagnostic of the small-strain reduced formulation, not a measured internal strain. {'These values are incompatible with the small-strain formulation. This unconstrained fit is a diagnostic failure, not a physically admissible progression model. A separate integration-point strain-screened, last-observation-anchored variant is documented in RESULT.md.' if maxstrain>.05 else 'Small-strain kinematics remain an explicit approximation.'}

## Numerical evidence and its limits

The full campaign contains {q['required_comparisons']} contact/depth/domain comparisons. {len(convergence[~convergence.pass_gate])} fail the original 2% criterion, all in unloaded residual stress; the largest full-field change is {100*q['max_required_relative']:.4f}%. Full mechanical-field qualification remains failed. For the separate progression scope, every loaded field and unloaded displacement/strain/surface/straightedge comparison passes the unchanged 2% threshold. Its worst change is {100*convergence[(convergence.phase=='load')|(convergence.quantity!='stress')].relative.max():.4f}%; worst straightedge change is {100*convergence[convergence.quantity=='straightedge'].relative.max():.4f}%. All five temperatures and all four stacks are included. Cells 18 and 22 at 37.8 C required further L3-to-L4 contact references after earlier residual-stress differences of 2.0397% and 2.1400%; both original failures are retained. A separate through-depth refinement halves the vertical step at fixed horizontal mesh for every stack and temperature. The chosen production grid is judged against that further refinement with the same 2% threshold. The maximum recorded physical free-force residual is {maxphysical:.3g}, against 1e-8. Peak recorded process RSS was {maxrss:.2f} GiB on this 8 GiB Mac; resource records are retained.

The independent homogeneous plane-strain half-space surface comparison has {100*q['independent_benchmarks']['checks']['production_halfspace_surface_relative']:.4f}% relative error. Quadratic field/strain, uniform eigenstrain, positive-part quadrature, exact count-block accumulation, and an independent linear-program straightedge check pass. Independent raw-artifact convergence replay, station-first target replay, freeze verification, metric replay, and fresh retained-state equilibrium solves pass.

Physical forces and strain are evaluated with tensor row/column displacement differences and high/low displacement storage. The assembled-matrix residual is retained as a diagnostic because direct cancellation can corrupt it in extreme aspect-ratio, large-domain solves. The governing variational equations and force tolerance remain unchanged. The work check is the linear FE identity `u^T K u = u^T f_ep`; it is not a demonstrated thermodynamic traffic-work/dissipation balance for a plasticity law.

Earlier failed 24/48 m domains, field mesh comparisons and precision attempts remain failed in qualifications 001-005 and diagnostic logs. The final mathematical half-space approximation uses a remote box {S['extent']} m wide/deep; this is not a claim of measured homogeneous geology to that depth. Grading keeps the near-contact mesh fixed while moving the remote boundary.

The scoped decision supports numerical adequacy of the one-way progression source/deformation/observation quantities. It does not qualify the unloaded residual stresses. This scope was narrowed after failed depth preflight, before fitting or scoring rut outcomes; no failed gate was relabeled as passing. They do not establish a unique irreversible mixture law, physical profile registration, measured load pulses, internal layer shares, or general new-road accuracy.

![Modeled transverse surfaces](evaluation_001/SURFACES.png)

## Delivered artifacts and reproduction

- {link('Monthly rutting progression',M/'MONTHLY_PROGRESSION.csv')}: frozen primary curves in date/ESAL coordinates, both wheelpaths and scalar.
- {link('Paired observations and all predictions',E/'PAIRED_PREDICTIONS.csv')}, {link('metrics',E/'METRICS.csv')}, {link('wheelpath errors',E/'WHEELPATH_METRICS.csv')}, and {link('parameters',M/'PARAMETERS.csv')}.
- {link('Scoped target decision',P/'SCOPE_DECISION.json')}, {link('failed full-field decision',Q/'DECISION.json')}, {link('convergence',Q/'CONVERGENCE.csv')}, and {link('independent verification',E/'VERIFICATION.json')}.
- `model_001/states/`: last-calibration and last-evaluation nodes, connectivity, layer IDs, high/low unloaded displacement, quadrature permanent strain, basis weights and source force. `model_001/kernels/` contains the progression-scoped temperature bases; residual stresses are not fully qualified.
- {link('Frozen field-query CLI',P/'query_fields.py')} and {link('bounded example queried fields',P/'evaluation_002/EXAMPLE_FIELDS.csv')}.
- {link('Model runner',P/'run_model.py')}, {link('production solver',P/'fem_contact_physical.py')}, {link('input/progression protocol',P/'PROTOCOL.md')}, {link('source manifest',P/'SOURCE_MANIFEST.json')}, and {link('reproduction instructions',P/'README.md')}.

Existing LTPP work and source databases have not been modified. No neural surrogate was trained and no arbitrary-new-road validation is claimed. Extending the model to another MnROAD episode requires a new material/geometry/exposure link, an intervention/initial-state decision, numerical qualification, and separate early/later evaluation; reusing these fitted multipliers on an unrelated road is unsupported.

## Primary references

The downloaded measurement reference was visually checked on PDF pages 146-147 (printed pages 134-135): {link('local reference copy',P/'references/MNRC_2009_06.pdf')}.

'''+ '\n'.join(f'- [{label}]({url})' for label,url in sources)+'\n'
 (P/'REPORT.md').write_text(text)

if __name__=='__main__':main()
