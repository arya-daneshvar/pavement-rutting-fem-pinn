from pathlib import Path
import hashlib,json,platform
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch,sklearn,catboost
from search import Encoder,Deep,predict,metrics,weights
import joblib
R=Path(__file__).resolve().parent;O=R/'run_001'

def main():
    d=pd.read_csv(R/'dataset.csv');pr=pd.read_csv(O/'reserved_predictions.csv'); sel=json.loads((O/'SELECTION_BEFORE_TEST.json').read_text());sc=pd.read_csv(O/'search_scores.csv'); protocol=json.loads((O/'PROTOCOL.json').read_text()); cols=json.loads((R/'features.json').read_text())
    test=d.merge(pr[['row_id','selected_prediction_mm','deep_prediction_mm','training_mean_mm']],on='row_id',validate='one_to_one')
    bundle=joblib.load(O/'predictor.joblib')
    deep=joblib.load(O/f"trial_{sel['best_deep']}.joblib");joblib.dump(dict(models=[deep],features=cols,selection={'trial':sel['best_deep']}),O/'deep_predictor.joblib')
    # Replay with only the whitelisted scenario fields, no outcome or section column.
    replay=np.mean([predict(m,test[cols]) for m in bundle['models']],axis=0)
    assert np.allclose(replay,test.selected_prediction_mm)
    saved=json.loads((O/'reserved_metrics.json').read_text())
    for name,col in [('selected','selected_prediction_mm'),('best_deep','deep_prediction_mm'),('training_mean','training_mean_mm')]:
        m=metrics(test,test[col].to_numpy())
        for key in ['RMSE_mm','MAE_mm','R2']:assert abs(m[key]-saved[name][key])<1e-6
    assert len(sc)==protocol['n_trials']==192
    contract=json.loads((R/'data_contract.json').read_text())
    for name,digest in contract['source_hashes'].items():
        assert hashlib.sha256((R.parent/'02 - First test/data/interim'/name).read_bytes()).hexdigest()==digest
    assert not set(protocol['test_groups'])&set(protocol['dev_groups'])
    rng=np.random.default_rng(3201);ids=sorted(test.physical_id.unique());ix=rng.integers(0,len(ids),(3000,len(ids)))
    losses=test.assign(sq=(test.selected_prediction_mm-test.target_mm)**2,absolute=(test.selected_prediction_mm-test.target_mm).abs()).groupby('physical_id')[['sq','absolute']].mean().loc[ids]
    ci=dict(RMSE_mm=np.quantile(np.sqrt(losses.sq.to_numpy()[ix].mean(1)),[.025,.975]).tolist(),MAE_mm=np.quantile(losses.absolute.to_numpy()[ix].mean(1),[.025,.975]).tolist())
    (O/'bootstrap.json').write_text(json.dumps(ci,indent=2))
    # Separate trajectory diagnostic; never used in training or model selection.
    source=pd.read_csv(R.parent/'02 - First test/data/interim/rutting_observations_all_gps1.csv');source=source[source.valid_observation].copy()
    source['target_date']=pd.to_datetime(source.SURVEY_DATE).dt.date.astype(str)
    meta=source.groupby(['section_id','target_date'],as_index=False).agg(device=('T_PROF_DEVICE_CODE',lambda v:'|'.join(sorted(set(v.astype(str))))),width=('PVMT_WIDTH','median'))
    test=test.merge(meta,on=['section_id','target_date'],how='left',validate='one_to_one');pairs=[]
    for section,g in test.groupby('section_id'):
        g=g.sort_values('target_date')
        for j in range(1,len(g)):
            a,z=g.iloc[j-1],g.iloc[j]
            if a.device!=z.device or not np.isfinite([a.width,z.width]).all() or abs(a.width-z.width)>.02:continue
            pairs.append(dict(section_id=section,physical_id=z.physical_id,origin_date=a.target_date,target_date=z.target_date,observed_change_mm=z.target_mm-a.target_mm,predicted_change_mm=z.selected_prediction_mm-a.selected_prediction_mm))
    pairs=pd.DataFrame(pairs);pairs.to_csv(O/'reserved_trajectory_changes.csv',index=False)
    if len(pairs)>1:
        w=weights(pairs);y=pairs.observed_change_mm.to_numpy();p=pairs.predicted_change_mm.to_numpy();den=np.sum(w*(y-np.average(y,weights=w))**2)
        change=dict(pairs=len(pairs),sections=pairs.physical_id.nunique(),RMSE_mm=float(np.sqrt(np.average((p-y)**2,weights=w))),R2=float(1-np.sum(w*(p-y)**2)/den),zero_change_RMSE_mm=float(np.sqrt(np.average(y**2,weights=w))),scope='differences of independently forecast endpoints with different origin dates; diagnostic only, not fixed-origin multi-horizon validation')
    else:change=dict(pairs=len(pairs),scope='insufficient compatible adjacent surveys')
    (O/'trajectory_diagnostic.json').write_text(json.dumps(change,indent=2))
    rows=[]
    for k,g in test.groupby(pd.cut(test.age_years,[0,5,10,20,100],include_lowest=True),observed=True):
        if len(g)>1:rows.append(dict(age=str(k),**metrics(g,g.selected_prediction_mm.to_numpy())))
    pd.DataFrame(rows).to_csv(O/'age_metrics.csv',index=False)
    fig,ax=plt.subplots(1,3,figsize=(15,4.3));ax[0].plot(sc.trial+1,sc.RMSE_mm.cummin(),color='#287c8e');ax[0].set(xlabel='Configurations evaluated',ylabel='Best development CV RMSE (mm)',title='Search progress')
    y=test.target_mm;p=test.selected_prediction_mm;mx=max(y.max(),p.max());ax[1].scatter(y,p,s=13,alpha=.5);ax[1].plot([0,mx],[0,mx],'k--',lw=1);ax[1].set(xlabel='Measured summary rut (mm)',ylabel='Predicted rut (mm)',title='Reserved physical sites')
    if (R/'example_trajectory_predictions.csv').exists():
        t=pd.read_csv(R/'example_trajectory_predictions.csv');ax[2].plot(t.age_years,t.predicted_rut_mm);ax[2].set(xlabel='Pavement age (years)',ylabel='Predicted rut (mm)',title='Illustrative constant-input scenario')
    fig.tight_layout();fig.savefig(O/'evaluation.png',dpi=180);plt.close(fig)
    best=sc.sort_values('RMSE_mm').drop_duplicates('family');best.to_csv(O/'family_leaders.csv',index=False)
    report='''# Unanchored brute-force rutting prediction

Completed 17 October 2026. All 192 predeclared configurations were evaluated. No previous rut depth, rut anchor, surface profile, section identity, or FEM output is an input. The prediction is absolute maximum-mean wire-reference rut depth in millimetres.

## Search and evaluation

The broader published-summary dataset contains 1,629 valid survey-date labels from 433 construction cycles at 226 physical sites. Repeat runs on one date are averaged. This endpoint differs from the exact reconstructed-profile target in the previous experiment; its scores are not directly comparable.

20% of physical sites were reserved before fitting. Remaining sites were split into three development folds. Every preprocessing step and estimator was fitted only on training folds. Development predictions selected hyperparameters and ensembles. The selection file was saved before any reserved outcomes were scored. Entire construction cycles at a physical site remain together. These source records had prior project exposure, so the reserve is within-run confirmation rather than independent external validation.

The fixed search covered 96 neural configurations (plain, residual and gated networks; 1–4 blocks; widths 16–96; tanh/SiLU; dropout; weight decay; optimizer learning rate; 100–400 epochs; squared/Huber loss), 48 CatBoost configurations, 16 extra-trees configurations, 12 histogram-boosting configurations, 12 support-vector regressions and 8 ridge models. Raw/log/both feature transforms and raw/log targets were included where declared. Equal-average ensembles of the best families were also selected using development results only. Neural models predict absolute depth directly, with no anchored residual or linear skip.

## Reserved-site results

| Predictor | RMSE (mm) | MAE (mm) | Absolute-depth R² |
|---|---:|---:|---:|
'''
    for name,m in saved.items():report+=f"| {name} | {m['RMSE_mm']:.3f} | {m['MAE_mm']:.3f} | {m['R2']:.3f} |\n"
    report+=f"\nReserved evaluation: {len(test)} observations at {test.physical_id.nunique()} physical sites. Selected model: `{sel['winner']['name']}`, trials {sel['winner']['trials']}. Section-bootstrap 95% RMSE interval: {ci['RMSE_mm'][0]:.3f}–{ci['RMSE_mm'][1]:.3f} mm. This describes sampling uncertainty, not a calibrated per-forecast interval.\n\n"
    report+='## Best development result by family\n\n| Family | RMSE (mm) | R² |\n|---|---:|---:|\n'
    for _,m in best.iterrows():report+=f"| {m.family} | {m.RMSE_mm:.3f} | {m.R2:.3f} |\n"
    report+='\nDevelopment scores are selection-biased and should not replace the reserved scores. All trials, including poor results, are in `run_001/search_scores.csv`.\n\n'
    report+='## Progression evidence\n\n'
    if 'R2' in change:report+=f"For {change['pairs']} compatible adjacent survey pairs at {change['sections']} reserved sites, differencing the two independently forecast endpoints gives change RMSE {change['RMSE_mm']:.3f} mm and change R² {change['R2']:.3f}; zero-change RMSE is {change['zero_change_RMSE_mm']:.3f} mm. "
    report+='This is a trajectory-shape diagnostic with different forecast origins, not a validated fixed-origin progression forecast. Absolute-depth accuracy alone does not prove accurate progression. No high-accuracy claim is inferred from development tuning. The aspirational search criterion was absolute R² ≥ 0.8 and RMSE ≤ 2 mm; this criterion did not alter splits or remove difficult cases.\n\n'
    report+='''## Inputs and evidence status

Twenty-seven whitelisted inputs describe pavement age, construction-cycle age, thickness, material properties, geography (state code), season, and historical climate/traffic. Survey device and survey outcome metadata are excluded. Missing ages remain missing; no age is inferred from the first rut observation. Missing material values retain missing status and are imputed inside training folds; previously supplied fallback moduli are not treated as measurements.

Each row represents a one-year-ahead forecast. Climate uses at most the prior ten complete years and traffic the prior five complete years, strictly before the forecast-origin year. Lifetime exposure is a declared approximation: recent median annual traffic times age, not observed cumulative traffic. In a future scenario, climate and traffic must be supplied as historical/scenario inputs, without future measured outcomes. The example trajectory holds those inputs constant while changing age/exposure, so it is illustrative rather than validated climate/traffic evolution.

Static layer/material summaries are retrospective; source measurement availability dates have not been qualified. Some dynamic modulus values are predicted rather than laboratory measured. These conditions limit an operational forecasting claim even with separated test sites. Maintenance, physical survey registration and measurement noise remain unresolved. The model is empirical and has no qualified mechanics constraints; scenario curves may be nonmonotonic and extrapolation may fail.

## Run predictions

From this folder:

```sh
python3 infer.py --input example_input.csv --output prediction.csv
python3 infer.py --input example_trajectory.csv --output trajectory.csv
python3 infer.py --model run_001/deep_predictor.joblib --input example_input.csv --output deep_prediction.csv
```

Use `example_input.csv` as the editable feature schema. It contains no rut target or history. Blank values are allowed and imputed from development training data. All feature columns must be present. Output adds `predicted_rut_mm`. Only load trusted local model bundles.

The selected development-trained model is `run_001/predictor.joblib`. It preserves replay of reserved-site performance rather than fitting reserved labels after evaluation. The best deep-only model is separately saved as its trial bundle, identified by `best_deep` in `SELECTION_BEFORE_TEST.json`. All model IDs/configurations, out-of-fold predictions, reserved predictions, source hashes and checks are saved. Existing experiments were preserved.

To reproduce, use the recorded package versions, run `prepare.py`, then `search.py` with a new output directory. The search refuses to overwrite its current run. `report.py` independently recomputes scores, tests inference with outcome/identity columns absent, and generates the figure. No additional tuning was performed after reserved results were opened.

![Evaluation and scenario](run_001/evaluation.png)
'''
    (R/'README.md').write_text(report)
    env=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,torch=torch.__version__,sklearn=sklearn.__version__,catboost=catboost.__version__,matplotlib=matplotlib.__version__);(O/'environment.json').write_text(json.dumps(env,indent=2))
    manifest={str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in R.rglob('*') if p.is_file() and '__pycache__' not in str(p) and p.name!='manifest.json'};(O/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps(dict(verified=True,reserved=saved,progression_diagnostic=change),indent=2))
if __name__=='__main__':main()
