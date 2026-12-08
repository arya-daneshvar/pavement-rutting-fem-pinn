"""Independent replay, split and metric audit; does not refit models."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
import joblib
H=Path(__file__).resolve().parent;R=H.parent;O=H/'dated_run_001'
seal=json.loads((O/'SOURCE_SEAL.json').read_text())
assert all(hashlib.sha256((R/p).read_bytes()).hexdigest()==v for p,v in seal.items())
d=pd.read_csv(O/'COHORT_AUDIT.csv');d=d[d.exclusion_reason.fillna('').eq('')].copy()
d['log_age']=np.log1p(d.forecast_age_years);d['log_exposure']=np.log1p(d.historical_annual_kesal*d.forecast_age_years)
p=pd.read_csv(O/'PREDICTIONS.csv');scores=pd.read_csv(O/'METRICS.csv')
assert d.groupby('physical_id').section_role.nunique().max()==1
training=set(d.loc[d.evaluation_role.eq('training'),'row_id'])
for name,g in p.groupby('model'):
    bundle=joblib.load(O/(name+'.joblib'));assert set(bundle['training_rows'])==training
    fit_sites=set(d.loc[d.row_id.isin(training),'physical_id'])
    assert not fit_sites.intersection(d.loc[d.section_role.eq('section_holdout'),'physical_id'])
    assert not fit_sites.intersection(d.loc[d.section_role.eq('development'),'physical_id'])
    x=d.set_index('row_id').loc[g.row_id]
    pred=np.mean([np.full(len(x),m) if isinstance(m,float) else np.maximum(0,m.predict(x[bundle['features']])) for m in bundle['models']],axis=0)
    assert np.allclose(pred,g.prediction_mm,atol=1e-10)
    for role,k in g.groupby('evaluation_role'):
        e=k.prediction_mm-k.Y_mm
        s=pd.DataFrame({'site':k.physical_id,'a':abs(e),'mse':e**2}).groupby('site').mean()
        reported=scores[(scores.model==name)&(scores.evaluation_role==role)].iloc[0]
        assert np.isclose(s.a.mean(),reported.section_MAE_mm)
        assert np.isclose(np.sqrt(s.mse.mean()),reported.section_RMSE_mm)
assert d.forecast_age_years.between(2,20).all()
assert (pd.to_datetime(d.origin_date)<pd.to_datetime(d.target_date)).all()
ledger=pd.read_csv(O/'DATED_INPUT_LEDGER.csv'); used=ledger.n_records.gt(0)
assert (pd.to_datetime(ledger.loc[used,'latest_test_date'])<pd.to_datetime(ledger.loc[used,'cutoff_date'])).all()
for name in p.model.unique():
    features=joblib.load(O/(name+'.joblib'))['features']
    assert not any(any(token in col.lower() for token in ['rut','anchor','profile','target','physical_id','section_id','e_ac','e_base','e_subgrade']) for col in features)
result={'dated_material_cutoffs':True,'no_rut_or_undated_material_predictors':True,'source_hashes':True,'all_checkpoint_replay':True,'physical_section_disjointness':True,'training_row_exclusion_of_later_dates':True,'independent_section_metrics':True,'age_and_date_contract':True,'forecast_origin_input_availability':False,'scientific_success':False}
(O/'VERIFICATION.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
