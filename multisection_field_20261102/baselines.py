"""Frozen empirical comparators, independent of unavailable FEM teachers."""
from pathlib import Path
import json,sys,hashlib,platform
import numpy as np,pandas as pd,joblib,sklearn
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import ExtraTreesRegressor,HistGradientBoostingRegressor
H=Path(__file__).resolve().parent;R=H.parent

def metrics(y,p):return dict(MAE_mm=float(np.mean(abs(y-p))),RMSE_mm=float(np.sqrt(np.mean((y-p)**2))))
def main():
 out=H/(sys.argv[1] if len(sys.argv)>1 else 'baselines_001');out.mkdir(exist_ok=False)
 a=H/'audit_001';d=pd.read_csv(R/'brute_force_rutting_20261017/dataset.csv');s=pd.read_csv(a/'SPLITS.csv');t=pd.read_csv(a/'TARGETS.csv')
 d=d.merge(s,left_on=['physical_id','section_id','target_date'],right_on=['physical_id','section_id','SURVEY_DATE'],validate='one_to_one')
 d=d.merge(t[['section_id','SURVEY_DATE','Y_mm','LLH_DEPTH_WIRE_REF_MEAN','RLH_DEPTH_WIRE_REF_MEAN']],on=['section_id','SURVEY_DATE'],validate='one_to_one')
 assert np.allclose(d.target_mm,d.Y_mm)
 features=json.loads((R/'brute_force_rutting_20261017/features.json').read_text())
 assert not any(any(q in c.lower() for q in ['rut','anchor','profile','target','section_id','physical_id']) for c in features)
 fit=d.evaluation_role.eq('training');X=d[features];targets=['Y_mm','LLH_DEPTH_WIRE_REF_MEAN','RLH_DEPTH_WIRE_REF_MEAN']
 settings=dict(seeds=[17,29,43],features=features,training_rows=int(fit.sum()),split_sha256=hashlib.sha256((a/'SPLITS.csv').read_bytes()).hexdigest(),
 models={'median':{},'ridge':{'alpha':10},'extra_trees':{'n_estimators':300,'min_samples_leaf':5,'max_features':.8},'hist_gradient':{'max_iter':200,'max_leaf_nodes':7,'l2_regularization':10,'learning_rate':.05}},
 target_fitting='Separate direct scalar and side heads; scalar score uses direct Y head. Max of side predictions is an additional diagnostic.',selection='No hyperparameter search or selection; all fixed models reported',limitations=['Retrospective static feature dates unqualified','Projected lifetime exposure is a scenario approximation, not measured cumulative traffic','All data have prior project exposure'])
 (out/'SETTINGS_BEFORE_FIT.json').write_text(json.dumps(settings,indent=2))
 predictions=[];scores=[];sections=[]
 for name in settings['models']:
  for seed in settings['seeds'] if name in ['extra_trees','hist_gradient'] else [17]:
   pred=np.zeros((len(d),3));bundle={}
   for j,target in enumerate(targets):
    if name=='median':model=None;pred[:,j]=d.loc[fit,target].median()
    elif name=='ridge':
     model=make_pipeline(SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True),StandardScaler(),Ridge(alpha=10))
    elif name=='extra_trees':model=make_pipeline(SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True),ExtraTreesRegressor(**settings['models'][name],random_state=seed,n_jobs=2))
    else:model=make_pipeline(SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True),HistGradientBoostingRegressor(**settings['models'][name],random_state=seed))
    if model is not None:model.fit(X.loc[fit],d.loc[fit,target]);pred[:,j]=model.predict(X)
    bundle[target]=model if model is not None else float(d.loc[fit,target].median())
   joblib.dump(dict(models=bundle,features=features,training_row_ids=d.loc[fit,'row_id'].tolist()),out/f'{name}_seed_{seed}.joblib')
   p=d[['row_id','physical_id','section_id','target_date','section_role','later_date','evaluation_role']+targets].copy();p['model']=name;p['seed']=seed
   for j,target in enumerate(targets):p['pred_'+target]=pred[:,j]
   p['pred_max_sides_mm']=np.max(pred[:,1:],axis=1);predictions.append(p)
   # Grouped and temporal evaluations are reported separately, with intersections explicit.
   masks={role:d.evaluation_role.eq(role) for role in ['training','training_site_later','development','section_holdout']}
   masks.update({role+'_later':d.section_role.eq(role)&d.later_date for role in ['development','section_holdout']})
   for role,mask in masks.items():
    if not mask.any():continue
    for j,target in enumerate(targets):scores.append(dict(model=name,seed=seed,evaluation=role,target=target,n=int(mask.sum()),physical_sections=int(d.loc[mask,'physical_id'].nunique()),**metrics(d.loc[mask,target].to_numpy(),pred[mask,j])))
   for (role,site),g in p.groupby(['evaluation_role','physical_id']):
    for target in targets:sections.append(dict(model=name,seed=seed,evaluation=role,physical_id=site,target=target,n=len(g),**metrics(g[target].to_numpy(),g['pred_'+target].to_numpy())))
   print(name,seed,flush=True)
 pd.concat(predictions,ignore_index=True).to_csv(out/'PREDICTIONS.csv',index=False)
 scores=pd.DataFrame(scores);scores.to_csv(out/'METRICS.csv',index=False);pd.DataFrame(sections).to_csv(out/'SECTION_METRICS.csv',index=False)
 scores.groupby(['model','evaluation','target'])[['MAE_mm','RMSE_mm']].agg(['mean','std','min','max']).to_csv(out/'SEED_VARIABILITY.csv')
 p=pd.concat(predictions);p['absolute_Y_error_mm']=abs(p.Y_mm-p.pred_Y_mm);p.sort_values('absolute_Y_error_mm',ascending=False).head(100).to_csv(out/'LARGEST_ERRORS.csv',index=False)
 (out/'ENVIRONMENT.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__),indent=2))
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 v=scores[(scores.target=='Y_mm')&scores.evaluation.isin(['section_holdout','training_site_later'])]
 fig,ax=plt.subplots(figsize=(8,4))
 for i,(role,g) in enumerate(v.groupby('evaluation')):
  q=g.groupby('model').RMSE_mm.agg(['mean','min','max']).reindex(list(settings['models']));ax.errorbar(np.arange(4)+i*.12,q['mean'],yerr=[q['mean']-q['min'],q['max']-q['mean']],fmt='o',label=role)
 ax.set_xticks(np.arange(4)+.06,list(settings['models']));ax.set_ylabel('Absolute wire-depth RMSE (mm)');ax.set_title('Previously inspected field data; empirical controls');ax.legend();fig.tight_layout();fig.savefig(out/'BASELINES.png',dpi=160)
 print(v.to_string(index=False))
if __name__=='__main__':main()
