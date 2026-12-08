"""Independent delivery checks for preservation, seals, actual solve counts and gate enforcement."""
from runtime import *
import pyarrow.parquet as pq
import numpy as np,pandas as pd

def main():
 checks={};q=json.loads((O/'PROTOCOL.json').read_text());decision=json.loads((O/'DECISION.json').read_text());num=json.loads((O/'NUMERICAL_DECISION.json').read_text());ledger=pd.read_csv(O/'COMPUTE_LEDGER.csv');seal=json.loads((O/'HELDOUT_SEAL.json').read_text());checks['protocol_seal']=sha(O/'PROTOCOL.json')==(O/'PROTOCOL.sha256').read_text().strip();checks['heldout_source_seal']=sha(ROOT/seal['source_path'])==seal['sha256']
 for role in ['initial_reference','calibration_1','calibration_2']:
  d=pq.read_table(O/f'profiles_{role}.parquet',columns=['VISIT_NO','role','registered_x_m','registered_y_m']).to_pandas();checks[f'{role}_no_heldout']=not d.VISIT_NO.eq('29AA01SH').any() and d.role.eq(role).all();checks[f'{role}_no_invented_registration']=d[['registered_x_m','registered_y_m']].isna().all().all()
 checks['structural_budget']=num['actual_structural_trajectories_started']<=q['budgets']['structural_trajectories'] and int(ledger.factorizations.sum())==num['actual_structural_trajectories_started'];checks['failed_gates_enforced']=decision['fit_calls']==0 and decision['heldout_elevation_reads']==0 and not (O/'PREDICTION_SEAL.json').exists();checks['no_fabricated_predictions']=not (O/'predictions.parquet').exists();checks['resource_cap_completed']=bool(ledger.peak_RSS_bytes.max()<=q['budgets']['RSS_bytes']);checks['all_field_metrics_retained']=len(pd.read_csv(O/'CONVERGENCE.csv'))>1000
 manifest=json.loads((O/'FULL_INPUT_MANIFEST.json').read_text());checks['historical_inputs_preserved']=all(sha(ROOT/k)==v['sha256'] for k,v in manifest.items());checks['report_exists']=(O/'REPORT.md').stat().st_size>5000;checks['figure_exists']=(O/'NUMERICAL_DIAGNOSTICS.png').stat().st_size>10000
 checks={k:bool(v) for k,v in checks.items()};save('DELIVERY_VERIFICATION.json',{'checks':checks,'pass':all(checks.values()),'note':'delivery integrity pass does not turn failed scientific gates into passes'});assert all(checks.values()),checks;print('DELIVERY CHECKS PASS',len(checks))
if __name__=='__main__':main()
