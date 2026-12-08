"""Independent delivery-contract checks beyond the experiment's own verifier."""
from pathlib import Path
import json,hashlib,re,subprocess,sys,tempfile
import numpy as np
import pandas as pd
H=Path(__file__).resolve().parent;R=H.parent
def main():
 out=H/'ROOT_AUDIT_PENDING_REPRODUCTION.json'
 if out.exists():raise FileExistsError(out)
 checks={};d=pd.read_csv(H/'cohort_002/ELIGIBLE_ROWS.csv');allrows=pd.read_csv(H/'cohort_002/ALL_ROWS.csv')
 assert len(d)==526 and d.physical_id.nunique()==123
 assert not d.exclusion_reason.notna().any()
 start=pd.to_datetime(d.CONSTRUCTION_DATE);origin=pd.to_datetime(d.origin_date);target=pd.to_datetime(d.target_date)
 assert start.notna().all() and (start<origin).all() and not d.date_conflict.any() and not d.construction_after_first.any()
 traffic_start=pd.to_datetime(d.assumed_traffic_start);assert (traffic_start>=start).all() and (target>traffic_start).all()
 assert np.allclose(d.assumed_N,1000*d.historical_annual_kesal*(target-traffic_start).dt.total_seconds()/(365.25*86400))
 assert np.allclose(d.assumed_T_F,(d.historical_MEAN_ANN_TEMP_AVG+20)*1.8+32)
 checks['recorded_dates_positive_unanchored_exposure']=True
 tr=pd.read_csv(R/'02 - First test/data/interim/traffic_annual.csv',dtype={'SHRP_ID':str});cl=pd.read_csv(R/'02 - First test/data/interim/climate_annual.csv',dtype={'SHRP_ID':str})
 for a in [tr,cl]:a['physical_id']=a.STATE_CODE.astype(int).astype(str).str.zfill(2)+'_'+a.SHRP_ID.str.zfill(4)
 max_traffic_error=0.;max_climate_error=0.
 for _,r in d.iterrows():
  cutoff=pd.Timestamp(r.origin_date).year
  a=tr[(tr.physical_id==r.physical_id)&(tr.YEAR<cutoff)&(tr.YEAR>=cutoff-5)]
  b=cl[(cl.physical_id==r.physical_id)&(cl.YEAR<cutoff)&(cl.YEAR>=cutoff-10)]
  max_traffic_error=max(max_traffic_error,abs(float(a.KESAL_YEAR.median())-r.historical_annual_kesal))
  max_climate_error=max(max_climate_error,abs(float(b.MEAN_ANN_TEMP_AVG.mean())-r.historical_MEAN_ANN_TEMP_AVG))
 assert max_traffic_error<1e-9 and max_climate_error<1e-9
 checks['all_rate_and_climate_windows_recomputed_strictly_before_origin']=True
 obs=pd.read_csv(R/'multisection_field_20261102/audit_001/TARGETS.csv');assert np.array_equal(obs.Y_mm,np.maximum(obs.LLH_DEPTH_WIRE_REF_MEAN,obs.RLH_DEPTH_WIRE_REF_MEAN))
 checks['all_original_1629_scalar_labels_reconcile']=bool(len(obs)==1629)
 settings=json.loads((H/'pinn_001/SETTINGS_BEFORE_FIT.json').read_text())
 for path,digest in settings['sources'].items():assert hashlib.sha256((H/path).read_bytes()).hexdigest()==digest
 inputs=pd.read_csv(H/'verification_001/INFERENCE_INPUTS.csv');allowed={'row_id',*settings['inference_features'],'assumed_N','assumed_T_F','domain_width_m','domain_depth_m'}
 assert set(inputs.columns)==allowed and len(settings['inference_features'])==5
 with tempfile.TemporaryDirectory() as tmp:
  tmp=Path(tmp);bad=inputs.iloc[:1].copy();bad['Y_mm']=obs.Y_mm.iloc[0];bad.to_csv(tmp/'forbidden.csv',index=False)
  p=subprocess.run([sys.executable,str(H/'infer.py'),str(H/'pinn_001/seed_17.pt'),str(tmp/'forbidden.csv'),str(tmp/'prediction.csv')],capture_output=True,text=True)
  assert p.returncode!=0 and 'Input schema must contain only' in p.stderr and not (tmp/'prediction.csv').exists()
 checks['strict_inference_schema_rejects_outcome_input']=True
 status=pd.read_csv(H/'teachers_001/STATUS.csv');assert len(status)==123 and status.teacher_qualified.sum()==102
 for r in status.itertuples():assert (H/'teachers_001'/r.section_id/'TEACHER.npz').exists()==r.teacher_qualified
 checks['failed_numeric_cases_not_promoted']=True
 gates=pd.read_csv(H/'evaluation_001/PINN_DIAGNOSTIC_GATES.csv');assert len(gates)==306 and gates.all_diagnostic_gates_pass.sum()==0
 assert (H/'FINAL_REPORT.md').read_text().startswith('# Conditional LTPP FEM-to-PINN experiment: negative result')
 assert not json.loads((H/'verification_001/VERIFICATION.json').read_text())['field_physics_validated']
 checks['neural_and_physical_validation_failures_explicit']=True
 for name in ['FINAL_REPORT.md','README.md']:
  text=(H/name).read_text()
  for link in re.findall(r'\]\(([^)]+)\)',text):
   if not link.startswith(('https://','http://','#')):assert (H/link.split('#')[0]).exists(),(name,link)
 checks['final_report_and_README_links_exist']=True
 original=json.loads((H/'BASELINE_REPLAY.json').read_text());assert original['all_saved_metrics_recomputed'] and original['checkpoint_replay_max_difference_mm']<1e-9
 checks['existing_empirical_checkpoint_replay_pass']=True
 result=dict(primary_contract_checks_pass=all(checks.values()),checks=checks,max_preorigin_rate_recompute_error=max_traffic_error,max_preorigin_climate_recompute_error=max_climate_error,remaining='Fresh end-to-end reproduction and cross-run numerical/checkpoint agreement; final delivery seal',initial_conditions_recovered=False,internal_mechanics_validated=False)
 out.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
