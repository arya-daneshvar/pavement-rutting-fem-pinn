"""Generate final bounded-pilot decision from actual saved diagnostics, including failures."""
from runtime import *
import pandas as pd,numpy as np
from resample_states import project_case
from diagnostics import build
from gates import decisions

def main():
 cases=[]
 for p in sorted((O/'numerics').glob('*.json')):
  d=json.loads(p.read_text())
  if 'algebraic_pass' in d:cases.append(d)
 assert cases,'no structural results'
 for d in cases:project_case(d['name'])
 df=build();summary=df.groupby('comparison',sort=False).agg(max_relative=('relative','max'),pass_gate=('pass_gate','all')).reset_index();summary.to_csv(O/'CONVERGENCE_SUMMARY.csv',index=False)
 time_rows=df[df.comparison=='time_half_to_quarter'];domain=df[df.comparison.isin(['width_12_to_16','depth_8_to_12','length_24_to_48','joint_extension'])];kernel=df[df.comparison.str.startswith('kernel_')]
 fine_complete=any(d['name']=='mesh2_isolated' for d in cases)
 fine_supervisor=O/'numerics/mesh2_isolated_supervision.json'
 fine_aborted=fine_supervisor.exists() and not fine_complete and any(line.startswith('FACTOR ') for line in (O/'numerics_mesh2_isolated.log').read_text().splitlines())
 actual_started=len(cases)+2+int(fine_aborted)
 finest_rows=df[df.comparison=='mesh_1_to_2']
 mesh_pass=fine_complete and len(finest_rows)>0 and finest_rows.pass_gate.all()
 num={'completed_structural_trajectories':len(cases),'interrupted_started_trajectories':2,'actual_structural_trajectories_started':actual_started,'structural_cap':18,'preallocation_rejections':1+int(fine_supervisor.exists() and not fine_complete and not fine_aborted),'all_completed_algebraic_pass':all(d['algebraic_pass'] for d in cases),'three_mesh_levels_completed':fine_complete,'mesh_gate_pass':bool(mesh_pass),'mesh_reason':'see finest isolated retry and CONVERGENCE.csv; no thresholds relaxed','time_gate_on_coarse_mesh':bool(len(time_rows)>0 and time_rows.pass_gate.all()),'domain_gate_on_coarse_mesh':bool(len(domain)>0 and domain.pass_gate.all() and domain.comparison.nunique()==4),'kernel_feedback_on_coarse_mesh':bool(len(kernel)>0 and kernel.pass_gate.all() and kernel.comparison.nunique()==3),'entry_departure_gate':'not_qualified','aggregation_gate':'not_started_after_failed_mesh_gate','all_required_gates_pass':False,'thresholds_unchanged':True,'no_field_inversion_allowed':True}
 assert num['actual_structural_trajectories_started']<=18
 save('NUMERICAL_DECISION.json',num)
 ledger=[]
 for d in cases:ledger.append({'case':d['name'],'status':'completed','wall_seconds':d['wall_seconds'],'factorizations':1,'elements':d['elements'],'DOF':d['DOF'],'steps':d['steps'],'peak_RSS_bytes':d['peak_RSS_bytes']})
 interrupted=json.loads((O/'numerics/mesh1_attempt1_supervision.json').read_text());ledger.append({'case':'mesh1_attempt1','status':'swap_abort','wall_seconds':interrupted['wall_seconds'],'factorizations':1,'peak_RSS_bytes':interrupted['measured_peak_RSS_bytes']})
 # First failed attempt measured factor time from its retained log; total process time was not instrumented.
 ledger.append({'case':'mesh0_attempt1','status':'implementation_error_before_time_loop','wall_seconds':None,'factorizations':1,'steps':0,'peak_RSS_bytes':None})
 rejected=json.loads((O/'numerics/mesh2_supervision.json').read_text());ledger.append({'case':'mesh2','status':'headroom_rejected_before_allocation','wall_seconds':rejected['wall_seconds'],'factorizations':0,'steps':0,'peak_RSS_bytes':rejected['measured_peak_RSS_bytes']})
 if fine_aborted:
  ff=json.loads(fine_supervisor.read_text());ledger.append({'case':'mesh2_isolated','status':'aborted','wall_seconds':ff['wall_seconds'],'factorizations':1,'peak_RSS_bytes':ff['measured_peak_RSS_bytes']})
 if fine_supervisor.exists() and not fine_complete and not fine_aborted:
  ff=json.loads(fine_supervisor.read_text());ledger.append({'case':'mesh2_isolated','status':'headroom_rejected_before_allocation','wall_seconds':ff['wall_seconds'],'factorizations':0,'steps':0,'peak_RSS_bytes':ff['measured_peak_RSS_bytes']})
 ledger=pd.DataFrame(ledger);ledger.to_csv(O/'COMPUTE_LEDGER.csv',index=False)
 maxrss=int(ledger.peak_RSS_bytes.max());measured=float(ledger.wall_seconds.sum());save('COMPUTE_SUMMARY.json',{'instrumented_structural_wall_seconds':measured,'unmeasured_attempts':['first implementation failure before time loop; factor measured 0.696 s'],'factorizations':int(ledger.factorizations.sum()),'structural_trajectories_started':actual_started,'peak_process_RSS_bytes':maxrss,'fitting_evaluations':0,'library_cases':0,'output_bytes_before_final_manifests':sum(p.stat().st_size for p in O.rglob('*') if p.is_file()),'compute_limit_seconds':43200,'structural_limit_seconds':14400,'budget_exhausted':actual_started>=18,'implementation_time_excluded':True})
 checks,stages=decisions();save('DOWNSTREAM_STAGE_DECISIONS.json',{'checks':checks,'stages':stages,'fit_calls':0,'library_cases':0,'heldout_elevation_reads':0,'no_placeholder_predictions_or_scores':True})
 save('DECISION.json',{'result':'inconclusive_not_promoted','execution_state':'bounded_execution_stopped_at_mandatory_data_numerical_and_resource_gates','fully_qualified_field_experiment_completed':False,'numerical_gate_pass':False,'registered_physical_evolution_qualified':False,'qualified_rich_traffic_forcing':False,'FEM_started':True,'completed_structural_trajectories':len(cases),'actual_structural_trajectories_started':actual_started,'fit_calls':0,'heldout_elevation_reads':0,'historical_predictions_not_reused_as_new_results':True,'next_work_requires_new_numerical_resource_protocol':'independently passed three-level checks and a separately declared resource/solver plan before more structural work; no automatic expansion beyond 18 trajectories','evidence_recovery_needed':['release-specific NALS units and missing/overflow mass support','per-visit lane-edge/photocell/XML control and processing metadata','dated missing-day traffic coverage or declared reconstruction','wire implementation and edge support before official-wire superiority claims']})
 # Reproducible scientific figure: field refinement, time and boundary failures plus surface response.
 os.environ['MPLCONFIGDIR']=str(O/'.mplconfig')
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,axes=plt.subplots(1,2,figsize=(12,4.8));pick=summary[~summary.comparison.str.startswith('kernel_')];axes[0].barh(np.arange(len(pick)),np.maximum(pick.max_relative.to_numpy()*100,1e-7),color=np.where(pick.pass_gate,'#367a67','#b15c4d'));axes[0].set_yticks(np.arange(len(pick)),pick.comparison.str.replace('_',' '));axes[0].set_xscale('log');axes[0].axvline(2,color='black',ls='--',lw=1);axes[0].set_xlabel('Worst fixed-region/endpoint difference (%)');axes[0].set_title('Synthetic numerical checks (2% gate)');axes[0].invert_yaxis()
 for name,label in [('mesh0','Coarse'),('mesh1','Medium')]:
  d=np.load(O/'numerics'/f'{name}_samples_layerwise.npz');xx=np.linspace(-1.5,1.5,31);zz=d['unload__surface_mm'].reshape(31,9)[:,4];axes[1].plot(xx,zz,label=label)
 axes[1].set_xlabel('Transverse coordinate (m)');axes[1].set_ylabel('Unloaded downward displacement (mm)');axes[1].set_title('Single synthetic axle; A = 10⁻⁵ s⁻¹');axes[1].legend();axes[1].grid(alpha=.2);fig.tight_layout();fig.savefig(O/'NUMERICAL_DIAGNOSTICS.png',dpi=180);plt.close(fig)
 traffic=json.loads((O/'TRAFFIC_QUALIFICATION.json').read_text());coverage=json.loads((O/'COUNT_COVERAGE_QUALIFICATION.json').read_text());profile=json.loads((O/'PROFILE_PREPARATION.json').read_text());ver=json.loads((O/'MATERIAL_CONTACT_ELEMENT_VERIFICATION.json').read_text());mesh=df[df.comparison=='mesh_0_to_1'];worst=mesh.groupby('field').relative.max();sur=mesh[mesh.field=='surface_mm'];lines=['| Comparison | Worst relative difference | Pass all sampled fields/regions/endpoints? |','|---|---:|---|']
 for row in summary.itertuples():lines.append(f'| {row.comparison} | {100*row.max_relative:.3f}% | {row.pass_gate} |')
 text=f'''# Traffic-resolved FEM and inverse profile pilot — bounded execution

18 October 2026. Section 29-AA01, CN2. **Result: inconclusive; no field-calibrated forecast or promotion.**

The full plan was pursued through its executable prerequisite and structural qualification stages. Its mandatory gates prevent library construction, empirical fitting and held-out scoring. This is a completed bounded qualification attempt, **not completion of the intended calibrated forecasting experiment**. More runtime alone cannot supply missing traffic/control evidence or authorize exceeding the frozen structural solve cap.

## Work completed

| Plan stage | Actual result |
|---|---|
| 0: Freeze inputs and scope | FULL_INPUT_MANIFEST.json hashes historical inputs; PROTOCOL.json freezes numerical thresholds, laws and budgets. Writes confined to this successor. |
| 1: Traffic/observation contract | {traffic['rows']:,} spectrum rows, 57 months; native re-export confirms deficits; no renormalization or invented SI loads. |
| 2: Profile preparation | {profile['earlier_points']:,} earlier native points, 1,497 profiles; three role-separated files; twelve exact native station IDs; 2022 elevations unopened and source bytes sealed. Signed/affine tests pass; physical repeat registration unresolved. |
| 3: Material/contact/element | {len(ver['checks'])} independent checks passed for n=1 and n=2; positive dissipation, potential gradient, rotations, pure shear, pulse/unload, skew affine/rigid/assembled patch, force/moment and truncated-contact quadrature. |
| 4: Structural qualification | {len(cases)} completed moving-axle trajectories; {actual_started} started including interrupted attempts; finest completed: {fine_complete}. Mesh gate pass: {mesh_pass}. |
| 5: Pass library / cycle accumulation | Not started after failed numerical and unresolved forcing/observation gates. No six-sequence qualification claimed. |
| 6: Four scalar fits / controls / identification | Not started; zero objective calls. Synthetic parameter recovery under the intended field operator is also unqualified. |
| 7: Held-out evaluation | Not opened: no fitted parameters or frozen predictions exist. No forecast metrics fabricated. |
| 8: Report / preservation / compute | This report, CONVERGENCE.csv, full states, diagnostic figure, decision records and preservation verification. |

## Traffic and observation evidence

The 174 evaluation rows contain 87 exact unique records. The main window has 38 E-status months and 19 C/2H months. There are 1,430 class/group/month spectra; 289 differ from 100% by more than 0.1 percentage point, with sums 84–100.05%. The original Access stream yields identical percentages across all 86,960 project rows: this is not corrected by re-export. Unknown and excess mass remain explicit. The saved native SDR39 dictionary still leaves NALS load units blank. No upper tail support is invented.

The weight-stream count audit resolves {coverage['full_calendar_coverage_months']} full and {coverage['partial_coverage_months']} partial coverage months, with {coverage['missing_weight_days_total']} missing weight-days. Counts match the native monthly vehicle totals exactly. Average axle/group-category counts agree with rounding to 0.01. The day placements and first/last survey-month splits remain unresolved; calendar expansion would be reconstructed, not measured. Separate classification/weight streams are never added. Code 4 includes quad and 5+ groups, so an exact constituent multiplicity is unavailable.

The modern HSSV manual documents longitudinal/transverse averaging, lane-edge origin and zero-endpoint normalization, but permits lane-edge edits and SPS event checks. Source-specific ARD/XML controls were not recovered. See evidence/MODERN_LASER_OPERATOR.md and evidence/EVIDENCE_RECOVERY.md. Native shoulder offsets are retained, with registered coordinates null; no crops are centered or stretched to future ruts. The independent early wire roundtrip differs by up to {profile['wire_roundtrip_max_abs_mm']:.6f} mm. This is not instrument uncertainty and cannot be absorbed into a fitted mobility. The location of the 2016 repair and continued absence of interventions remain unresolved.

## Implemented mechanics and qualification

The connected graded HEX8 patch uses seven measured layer thicknesses, B-bar volumetric projection, fixed elastic storage-modulus approximations, and permanent flow only in five AC layers. The new SI event potential uses q0=1 MPa, beta=0.3 and positive A in s⁻¹; historical exposure-law eta values are not transferred. The tested moving reference is an assumed 80 kN axle, two 40 kN square wheel-equivalent contacts at ±0.9 m, 700 kPa, 25 m/s. Tire geometry and traffic speeds remain design assumptions. Synthetic geometry is flat pending registration; these are numerical tests, not section forecasts.

Implicit midpoint flow is solved by a converged contraction with elastic re-equilibration. Reactions, free residuals, physical dissipation and quadratic energy balance are checked independently. State persists through loading and instantaneous unloading; rest freezes permanent state by law. No delayed recovery is identified. Patch force/moment is assembled by consistent cell-split quadrature; pressure discontinuities are assessed through fixed bands and volume norms, not point singularities.

Completed cases have maximum free residual {max(d['free_residual_relative'] for d in cases):.3e}, reaction imbalance {max(d['reaction_relative'] for d in cases):.3e}, step energy defect {max(d['energy_step_relative'] for d in cases):.3e}, and global defect {max(d['energy_global_relative'] for d in cases):.3e}. Algebraic pass for all completed cases: **{num['all_completed_algebraic_pass']}**. Dissipation and energy defects are retained even for kernel approximations; a balance is not forced by subtracting an arbitrary remainder.

The reference used 502 steps, then 1,004 and 2,008 for the time checks, meeting the initial 20-steps/contact-dwell and quarter-cell-travel restrictions. Peak, loaded endpoint, unload and frozen-rest state are compared. Time refinement on the coarse mesh passes all declared sampled checks: **{num['time_gate_on_coarse_mesh']}**. This does not rescue spatial failures.

Coarse (2,772 elements) to medium (6,696) worst differences are stress {worst.get('stress',0)*100:.2f}%, strain {worst.get('strain',0)*100:.2f}%, permanent strain {worst.get('p',0)*100:.2f}% and surface {worst.get('surface_mm',0)*100:.2f}% using the frozen scale floors. Worst absolute sampled surface difference is {sur.difference_RMS.max():.6f} mm, including loaded transient response. The planned 19,200-element finest mesh initially failed headroom preflight while another process was active. It was retried in isolation with unchanged mesh/thresholds. Finest completed: **{fine_complete}**; finest-pair mesh gate pass: **{mesh_pass}**. See mesh2_isolated logs and convergence rows. Internal field qualification is not obtained merely by completing a finer solve.

Boundary extensions preserve the contact/central mesh; width, depth and length are changed separately and jointly. All norms use a fixed common physical volume with per-layer and contact/interface bands. Projection never interpolates across a layer discontinuity. Original state and sample exports are retained, alongside corrected layerwise diagnostic projections. Entry/departure stress truncation remains unqualified; no full-passage qualification is claimed merely from the central trajectory.

{chr(10).join(lines)}

See CONVERGENCE.csv for each field, endpoint, band, denominator, absolute error and verdict. Boundary and feedback tests are coarse-mesh diagnostics and cannot certify a failed mesh. Mobility checks at 10⁻⁷, 10⁻⁵ and 10⁻³ s⁻¹ are synthetic feedback scenarios, not a calibration basin or identified material range. The low pair was initially deferred for the isolated finest preflight, then completed in the remaining solve slots after that preflight failed without allocation. Coarse-mesh feedback result: **{num['kernel_feedback_on_coarse_mesh']}**; it cannot qualify a failed spatial mesh. Only n=2 structural trajectories were run; n=1 passed material tests but has no field result.

![Numerical diagnostics](NUMERICAL_DIAGNOSTICS.png)

## Resource use, failed attempts and stop decision

Instrumented structural process time totals {measured:.1f} s ({measured/60:.1f} min), excluding the uninstrumented total duration of the first failed implementation attempt (its factorization was measured at 0.696 s). Peak measured process RSS was {maxrss/1024**3:.3f} GiB. There were {int(ledger.factorizations.sum())} actual structural factorizations, including failed/interrupted attempts, at most one factor retained per process. The wall-time limits were not exhausted; {actual_started} of the 18 allowed structural trajectories were started. Mandatory qualification failures, rather than elapsed time alone, control the stop. All instrumented failures are in COMPUTE_LEDGER.csv; no optimistic extrapolation to the field experiment is made.

The first attempt exposed a floating-point duplicate-grid coordinate, producing an invalid time-step count. It failed immediately before time integration, was retained, and was repaired by canonicalizing grid coordinates. The first medium run was terminated on sustained swap growth while profile preparation was active. The isolated retry completed without additional swap growth. Both attempts count toward the structural budget. Both finest headroom rejections have zero allocations/solves and are recorded separately. No threshold was relaxed to accept a trajectory.

**Stop field escalation.** Unresolved qualified loads/reconstruction and repeat registration independently block physical history fitting. Failed/incomplete spatial qualification independently blocks field-qualified inversion. The reference library, cycle-jump verification, 48-call field fit matrix, controls and 2022 scoring therefore remain unexecuted. These missing stages are explicitly marked, not replaced with placeholder outputs. A surface-only emulator or a larger/higher-memory numerical campaign requires a separately frozen objective/resource protocol; this run does not silently change the question.

The deliverable is a reproducible solver/qualification attempt and a more precise evidence contract. It establishes neither better rutting prediction nor layer attribution nor no-rut-history transfer. The unsent IVR/control specification remains available for evidence recovery. All preservation results are in FULL_PRESERVATION_AFTER.json; use REPRODUCE.md and the case logs to inspect the execution.
'''
 (O/'REPORT.md').write_text(text);print(json.dumps(num,indent=2));print('MEASURED',measured,'RSS',maxrss)
if __name__=='__main__':main()
