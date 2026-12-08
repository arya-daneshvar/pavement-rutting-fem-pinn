"""Cross-run agreement after a complete fresh reproduction, without retraining."""
from pathlib import Path
import json,sys,hashlib
import numpy as np
import pandas as pd
import torch
H=Path(__file__).resolve().parent
def main():
 other=H.parent/(sys.argv[1] if len(sys.argv)>1 else 'conditional_fem_pinn_replay');out=H/'REPRODUCTION_VERIFICATION.json'
 if out.exists():raise FileExistsError(out)
 for root in [H,other]:
  assert (root/'FINAL_REPORT.md').exists()
  assert json.loads((root/'verification_001/VERIFICATION.json').read_text())['all_computational_checks_pass']
 differences={}
 for name,keys in [('METRICS.csv',['model','seed','evaluation','target']),('PAIRED_PREDICTIONS.csv',['model','seed','row_id'])]:
  a=pd.read_csv(H/'evaluation_001'/name).set_index(keys).sort_index();b=pd.read_csv(other/'evaluation_001'/name).set_index(keys).sort_index()
  assert a.index.is_unique and a.index.equals(b.index) and list(a.columns)==list(b.columns)
  numeric=list(a.select_dtypes(include='number').columns);delta=float(np.max(abs(a[numeric].to_numpy()-b[numeric].to_numpy())))
  assert np.isfinite(delta) and delta<1e-8
  for col in a.columns.difference(numeric):assert a[col].equals(b[col]),(name,col)
  differences[name]=delta
 a=pd.read_csv(H/'teachers_001/STATUS.csv').drop(columns='seconds').sort_values('section_id').reset_index(drop=True)
 b=pd.read_csv(other/'teachers_001/STATUS.csv').drop(columns='seconds').sort_values('section_id').reset_index(drop=True)
 pd.testing.assert_frame_equal(a,b,check_exact=False,rtol=1e-12,atol=1e-12)
 weight_differences={}
 for seed in [17,29,43]:
  a=torch.load(H/f'pinn_001/seed_{seed}.pt',map_location='cpu',weights_only=False);b=torch.load(other/f'pinn_001/seed_{seed}.pt',map_location='cpu',weights_only=False)
  assert a['settings']==b['settings'];assert a['state_dict'].keys()==b['state_dict'].keys()
  delta=max(float(torch.max(abs(a['state_dict'][key]-b['state_dict'][key]))) for key in a['state_dict'])
  assert delta<1e-8;weight_differences[str(seed)]=delta
 split='cohort_002/ELIGIBLE_ROWS.csv';assert hashlib.sha256((H/split).read_bytes()).hexdigest()==hashlib.sha256((other/split).read_bytes()).hexdigest()
 result=dict(full_fresh_reproduction_pass=True,reproduction_directory=str(other),comparison_tolerance=1e-8,max_absolute_differences=differences,checkpoint_max_weight_differences=weight_differences,numerical_promotion_decisions_identical=True,input_cohort_and_frozen_roles_identical=True,scientific_interpretation='Negative result reproduced; no model tuning or promotion',checkpoints=[17,29,43])
 out.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
