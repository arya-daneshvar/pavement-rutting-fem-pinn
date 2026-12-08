"""Paired field evaluation after all frozen computational stages finish."""
from pathlib import Path
import json,hashlib,platform
import numpy as np
import pandas as pd
H=Path(__file__).resolve().parent;R=H.parent
TARGETS={'Y_mm':'Y_mm','LLH_mm':'LLH_DEPTH_WIRE_REF_MEAN','RLH_mm':'RLH_DEPTH_WIRE_REF_MEAN'}
def metrics(y,p):
 e=np.asarray(p)-np.asarray(y)
 return dict(MAE_mm=float(np.mean(abs(e))),RMSE_mm=float(np.sqrt(np.mean(e*e))),bias_mm=float(np.mean(e)))
def masks(d):
 result={k:d.evaluation_role.eq(k) for k in ['training','training_site_later','development','section_holdout']}
 result.update({k+'_later':d.section_role.eq(k)&d.later_date.astype(str).str.lower().eq('true') for k in ['development','section_holdout']})
 return result
def main():
 out=H/'evaluation_001';out.mkdir(exist_ok=False)
 assert (H/'pinn_001/COMPLETED.json').exists()
 obs=pd.read_csv(R/'multisection_field_20261102/audit_001/TARGETS.csv')
 obs['row_id']=obs.section_id+'__'+obs.SURVEY_DATE
 labels=obs[['row_id',*TARGETS.values()]].loc[:,lambda x:~x.columns.duplicated()]
 p=pd.read_csv(H/'pinn_001/PREDICTIONS.csv').merge(labels,on='row_id',validate='many_to_one')
 long=[]
 for model in ['FEM','PINN']:
  q=p.copy()
  if model=='FEM':q=q.drop_duplicates('row_id');q['seed']=0
  q['model']=model
  for k in TARGETS:q['pred_'+k]=q[model+'_'+k]
  long.append(q[['row_id','section_id','physical_id','target_date','section_role','evaluation_role','later_date','seed','model',*TARGETS.values(),*['pred_'+k for k in TARGETS]]].loc[:,lambda x:~x.columns.duplicated()])
 b=pd.read_csv(R/'multisection_field_20261102/baselines_001/PREDICTIONS.csv');b=b[b.row_id.isin(p.row_id)]
 b['model']='existing_'+b.model
 for k,label in TARGETS.items():b['pred_'+k]=b['pred_'+label]
 long.append(b[long[0].columns]);allp=pd.concat(long,ignore_index=True)
 allp.to_csv(out/'PAIRED_PREDICTIONS.csv',index=False)
 scores=[];sections=[]
 for (model,seed),g in allp.groupby(['model','seed']):
  for role,mask in masks(g).items():
   if not mask.any():continue
   for k,label in TARGETS.items():
    scores.append(dict(model=model,seed=int(seed),evaluation=role,target=k,n=int(mask.sum()),physical_sections=g.loc[mask,'physical_id'].nunique(),**metrics(g.loc[mask,label],g.loc[mask,'pred_'+k])))
  for (role,site),ss in g.groupby(['evaluation_role','physical_id']):
   for k,label in TARGETS.items():sections.append(dict(model=model,seed=int(seed),evaluation=role,physical_id=site,target=k,n=len(ss),**metrics(ss[label],ss['pred_'+k])))
 scores=pd.DataFrame(scores);scores.to_csv(out/'METRICS.csv',index=False);pd.DataFrame(sections).to_csv(out/'SECTION_METRICS.csv',index=False)
 scores.groupby(['model','evaluation','target'])[['MAE_mm','RMSE_mm','bias_mm']].agg(['mean','std','min','max']).to_csv(out/'SEED_SUMMARY.csv')
 # Conditional paired physical-site bootstrap; average seeds before resampling.
 avg=allp.groupby(['row_id','physical_id','evaluation_role','model'],as_index=False).agg(pred=('pred_Y_mm','mean'),Y=('Y_mm','first'))
 rng=np.random.default_rng(20261103);contrasts=[]
 for role in ['section_holdout','training_site_later']:
  q=avg[avg.evaluation_role.eq(role)];pivot=q.pivot(index=['row_id','physical_id'],columns='model',values='pred');y=q.drop_duplicates('row_id').set_index(['row_id','physical_id']).Y.reindex(pivot.index).to_numpy()
  sites=pivot.index.get_level_values('physical_id');unique=sites.unique();groups=[np.flatnonzero(sites==site) for site in unique]
  for physics in ['FEM','PINN']:
   for baseline in [k for k in pivot.columns if k.startswith('existing_')]:
    ep=pivot[physics].to_numpy()-y;eb=pivot[baseline].to_numpy()-y
    draws=[]
    for _ in range(1000):
     ids=np.concatenate([groups[j] for j in rng.integers(0,len(groups),len(groups))]);draws.append(np.sqrt(np.mean(eb[ids]**2))-np.sqrt(np.mean(ep[ids]**2)))
    contrasts.append(dict(evaluation=role,physics=physics,baseline=baseline,RMSE_gain_mm=float(np.sqrt(np.mean(eb**2))-np.sqrt(np.mean(ep**2))),conditional_site_bootstrap_low_mm=float(np.quantile(draws,.025)),conditional_site_bootstrap_high_mm=float(np.quantile(draws,.975)),n_sites=len(unique)))
 pd.DataFrame(contrasts).to_csv(out/'PAIRED_BOOTSTRAP.csv',index=False)
 sens=pd.read_csv(H/'sensitivity_001/PREDICTIONS.csv').merge(labels,on='row_id',validate='many_to_one');ss=[]
 for (scenario,role),g in sens.groupby(['scenario','evaluation_role']):
  ss.append(dict(scenario=scenario,evaluation=role,n=len(g),mean_delta_primary_mm=float(g.delta_primary_mm.mean()),max_abs_delta_primary_mm=float(abs(g.delta_primary_mm).max()),**metrics(g.Y_mm_y,g.Y_mm_x)))
 pd.DataFrame(ss).to_csv(out/'SENSITIVITY_METRICS.csv',index=False)
 settings=json.loads((H/'pinn_001/SETTINGS_BEFORE_FIT.json').read_text());status=pd.read_csv(H/'teachers_001/STATUS.csv');cohort=pd.read_csv(H/'cohort_002/ELIGIBLE_ROWS.csv');traffic_audit=json.loads((H/'traffic_source_001/RESULT.json').read_text())
 coverage=cohort[['row_id','section_id','physical_id','evaluation_role']].merge(status[['section_id','domain_pass','mesh_pass','teacher_qualified']],on='section_id',validate='many_to_one')
 coverage.to_csv(out/'TEACHER_COVERAGE.csv',index=False)
 status[~status.teacher_qualified].to_csv(out/'NUMERICAL_FAILURES.csv',index=False)
 coverage_table=coverage.groupby(['evaluation_role','teacher_qualified']).agg(observations=('row_id','size'),physical_sections=('physical_id','nunique')).reset_index()
 coverage_table.to_csv(out/'TEACHER_COVERAGE_SUMMARY.csv',index=False)
 sources=[H/'PROTOCOL.md',H/'AMENDMENT_01.md',H/'AMENDMENT_02_COUNTS.md',H/'AMENDMENT_03_ASSEMBLY.md',H/'pinn_001/SETTINGS_BEFORE_FIT.json',H/'cohort_002/PROVENANCE.json',R/'multisection_field_20261102/audit_001/SPLITS.csv']
 (out/'PROVENANCE.json').write_text(json.dumps(dict(sources={str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,evaluation='retrospective conditional internal forecasting; all observations previously inspected',baseline_training='existing empirical controls trained on full original permitted training population; paired evaluation rows match, training population sizes differ',bootstrap='1000 physical-site resamples conditional on retained data/models; average seeds first; no external-validation interpretation'),indent=2))
 view=scores[(scores.target=='Y_mm')&scores.evaluation.isin(['section_holdout','training_site_later'])].groupby(['model','evaluation'])[['MAE_mm','RMSE_mm']].mean().reset_index()
 lines=['# Conditional multi-section FEM-to-PINN experiment','',
 'The reported results are conditional forecasting evidence on previously inspected LTPP data. Flat initial geometry and zero permanent state are assumptions at recorded construction dates. No prior measured rut or measured initial profile is an input. Initial conditions have not been recovered and internal mechanics have not been validated.','',
 f'Eligible cohort: {len(cohort)} observations, {cohort.physical_id.nunique()} physical sections. Numerically qualified: {int(status.teacher_qualified.sum())}/{len(status)} cycles; paired evaluation covers {p.row_id.nunique()} observations. Failed cycles remain in teachers_001/STATUS.csv and its per-cycle NUMERICS.csv files. Physical-section roles are unchanged; training-site latest dates are excluded from fitting.','',
 '## Qualification coverage by frozen role','',coverage_table.to_markdown(index=False),'',
 'Numerical exclusions use inputs and declared tolerances, never observed prediction errors. They can nevertheless change the evaluated physical-input population, so the paired scores apply to the qualified subset, not automatically the entire eligible cohort. Numerical failure IDs and individual gate results remain in NUMERICAL_FAILURES.csv.','',
 '## Primary scalar errors','',view.to_markdown(index=False,floatfmt='.3f'),'',
 'These MAE/RMSE values are means of per-seed metrics. The paired bootstrap contrasts instead average seed predictions before scoring; the two aggregations are distinct. Sensitivity ranges are assumption scenarios, not calibrated uncertainty intervals.','',
 'Existing empirical baselines use their original broader training population; evaluation rows are paired exactly. They predict the direct published Y target; the physical models predict displacement → wire sides → maximum. Side errors, site errors and seed ranges are supplied separately. A low teacher imitation error does not establish field forecasting skill. The original later-date role is retained: six eligible training-role sites have only a latest-date observation meeting conditional input eligibility, so this subset is not uniformly within-site extrapolation from eligible earlier observations. Amendment 02 corrects the earlier narrative count without changing selection or splits.','',
 '## Physical assumptions and interpretation','',
 'HMA-only irreversible compression follows the published FHWA power-law coefficient/exponents with the explicitly assumed k_z=1 adaptation. Base/subgrade are elastic. Plane strain, one homogeneous longitudinal slice, symmetric 700 kPa strips, fixed Poisson ratios, stationary pre-origin median equivalent-axle forcing, and air-plus-20 C pavement temperature are modeling assumptions. Reference stiffnesses remain fixed; no temperature/frequency master-curve shift is inferred. Temperature changes the permanent-law factor, with separate and joint temperature/stiffness sensitivities. Stiffness engineering estimates are tagged; source material availability dates are not qualified. This is neither full MEPDG reproduction nor a recovered axle/rest history. Symmetric mechanical predictions cannot represent measured side asymmetry.','',
 f'The original annual-traffic source audit is in traffic_source_001/: {traffic_audit["source_rows"]:,} source records for eligible sites contain {traffic_audit["zero_records"]} zero, {traffic_audit["negative_records"]} negative and {traffic_audit["missing_records"]} missing ESAL values. The positive-only extraction policy and any affected rate windows are explicit in that audit. Source records can still be estimated/computed summaries, and missing calendar years remain reconstructed assumptions rather than measured zeros.','',
 'The load-count law integrates exact differences of N^.4791. Repetition-block invariance is the model-specific timestep check; it does not establish convergence of a moving-load or viscoelastic pulse solver. Elastic unloading is instantaneous, so rest-time invariance is an exact model limit. It does not show that field asphalt has no delayed recovery. Finite domains and meshes are qualified by the declared scalar tolerance, not by measured internal fields. The published max-of-wheeltrack-means labels are reconciled exactly, but the native processing/operator equivalence for every admitted device has not been independently rederived; the FEM wire-envelope mapping is an explicit conditional approximation.','',
 'Sensitivity outputs retain traffic .5/2, annual-record reconstruction, reset/traffic-start date shifts, temperature ±10 C, common stiffness .5/2, permanent coefficient .5/2, assumed nonzero permanent state, and a separate assumed 1mm initial depression. Date-shift scenarios change the hypothetical zero-state/exposure reference jointly; they do not add pre-construction loading while asserting the original construction-time zero state. The recorded construction date remains the primary assumption. These alternatives are not fitted to held-out outcomes and are not recovered measurements. The initial-depression sensitivity tests observation geometry separately from the equivalent-repetition initial-state sensitivity.','',
 'The PINN receives FEM displacement supervision and a sampled discrete weak equilibrium residual, with hard essential boundaries and a direct displacement-to-wire output. There is no scalar regression or discrepancy head. Sampling and finite training can leave equilibrium/surrogate errors; SURROGATE_ERRORS.csv reports them and verification reports full weak residuals. Neural failures are retained, not reclassified as physical validation.','',
 '## Reproducibility','',
 'From the workspace root: run prepare.py in a fresh cohort directory (use --estimated for the conditional engineering-property scenario), qualify.py/qualify_extended.py in fresh directories, teachers.py in a fresh directory, pinn.py in a fresh directory, then sensitivity.py and report.py. Paths for the delivered run are explicit in these scripts; archive/copy the package or update run paths under a new protocol for a full independent rerun. teachers.py resumes only completed cases with matching source seals. verify.py replays delivered artifacts without retraining. infer.py accepts only the strict permitted input schema and saved checkpoint; no teachers or future FEM solve are required.','',
 'All original failures, reference qualifications and the non-default-property-only failed coverage gate remain preserved. Absence of an engineering-default flag does not imply a measured modulus; AC E-star source records are marked LAB_MEASURED=N. Checkpoints, unit FEM fields, numerical records, inference inputs, predictions and paired comparisons are delivered alongside this report. See COMPLETION_AUDIT.md for requirement-level evidence and limitations.']
 (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,axs=plt.subplots(1,2,figsize=(12,4))
 for ax,role in zip(axs,['section_holdout','training_site_later']):
  v=view[view.evaluation.eq(role)];ax.barh(v.model,v.RMSE_mm);ax.set_xlabel('Y RMSE (mm)');ax.set_title(role.replace('_',' '));ax.grid(axis='x',alpha=.2)
 fig.suptitle('Conditional wire-depth forecasts: qualified retrospective subset');fig.tight_layout();fig.savefig(out/'COMPARISON.png',dpi=180);plt.close(fig)
 print(view.to_string(index=False))
if __name__=='__main__':main()
