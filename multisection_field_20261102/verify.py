"""Independently verify source preservation, split isolation and model replay."""
from pathlib import Path
import hashlib,json
import numpy as np,pandas as pd,joblib
H=Path(__file__).resolve().parent;R=H.parent;a=H/'audit_001';b=H/'baselines_001'
prov=json.loads((a/'PROVENANCE.json').read_text())
for path,expected in prov['sources'].items():
 if isinstance(expected,str):assert hashlib.sha256((R/path).read_bytes()).hexdigest()==expected,path
s=pd.read_csv(a/'SPLITS.csv');t=pd.read_csv(a/'TARGETS.csv');p=pd.read_csv(b/'PREDICTIONS.csv');m=pd.read_csv(b/'METRICS.csv')
assert s.groupby('physical_id').section_role.nunique().max()==1
assert s.groupby('section_id').section_role.nunique().max()==1
assert np.allclose(t.Y_mm,np.maximum(t.LLH_DEPTH_WIRE_REF_MEAN,t.RLH_DEPTH_WIRE_REF_MEAN))
d=pd.read_csv(R/'brute_force_rutting_20261017/dataset.csv');settings=json.loads((b/'SETTINGS_BEFORE_FIT.json').read_text())
assert hashlib.sha256((a/'SPLITS.csv').read_bytes()).hexdigest()==settings['split_sha256']
joined=d.merge(s,left_on=['physical_id','section_id','target_date'],right_on=['physical_id','section_id','SURVEY_DATE'],validate='one_to_one')
train=set(joined.loc[joined.evaluation_role.eq('training'),'row_id']);assert not train & set(joined.loc[joined.evaluation_role.ne('training'),'row_id'])
max_difference=0
for (name,seed),g in p.groupby(['model','seed']):
 bundle=joblib.load(b/f'{name}_seed_{seed}.joblib');assert set(bundle['training_row_ids'])==train
 x=d.set_index('row_id').loc[g.row_id,bundle['features']]
 for target,model in bundle['models'].items():
  pred=model.predict(x) if hasattr(model,'predict') else np.full(len(x),model)
  diff=float(np.max(abs(pred-g['pred_'+target].to_numpy())));max_difference=max(max_difference,diff);assert diff<1e-9
for row in m.itertuples():
 g=p[(p.model==row.model)&(p.seed==row.seed)]
 if row.evaluation.endswith('_later') and row.evaluation!='training_site_later':g=g[g.section_role.eq(row.evaluation[:-6])&g.later_date]
 else:g=g[g.evaluation_role.eq(row.evaluation)]
 err=g[row.target]-g['pred_'+row.target]
 assert len(g)==row.n and abs(np.sqrt(np.mean(err**2))-row.RMSE_mm)<1e-9 and abs(abs(err).mean()-row.MAE_mm)<1e-9
result=dict(source_hashes_unchanged=True,split_isolation=True,training_row_isolation=True,label_reconciliation=True,checkpoint_replay_max_difference_mm=max_difference,all_saved_metrics_recomputed=True,field_FEM_or_PINN_qualified=False)
(H/'VERIFICATION.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
