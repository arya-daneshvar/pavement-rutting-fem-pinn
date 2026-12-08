"""Cross-temperature/binder stress test. All donors 58 C; no refitting on target conditions."""
from run import ROOT, HORIZONS, make_data, fit_fold, direct
import numpy as np
import pandas as pd
d=make_data()
q=pd.read_csv(ROOT/'fhwa_2000_other_temperatures_raw.csv')
assert set(d.temperature_C)=={58} and set(q.temperature_C)=={46,52,70}
assert not set(d.site)&set(q.site)
assert not q.duplicated(['site','passes']).any()
settings=('level','early_growth')
results=[]
for site,g in q.groupby('site'):
    anchor=g.loc[g.passes.eq(500)].iloc[0]
    early=g.loc[g.passes.eq(100)].iloc[0]
    fam=anchor.binder_family
    train=d.loc[d.binder_family.ne(fam)].copy()
    assert fam not in train.binder_family.to_numpy()
    te=g.loc[g.passes.isin(HORIZONS)].copy()
    out=te.copy()
    assert len(out)>0
    inputs=te.drop(columns=['asphalt_raw_mm','total_raw_mm']).assign(t0=anchor.total_raw_mm,level=np.log(anchor.total_raw_mm),early_growth=np.log(anchor.total_raw_mm/early.total_raw_mm))
    assert not {'a0','asphalt_raw_mm','total_raw_mm'}&set(inputs.columns)
    out['persistence']=inputs.t0
    out['direct']=direct(train,inputs,settings)
    out['same_arch_no_layer']=fit_fold(train,inputs,settings,0.)[0]
    out['real_layer_train_only']=fit_fold(train,inputs,settings,.5)[0]
    train['asphalt_raw_mm']=.5*train.total_raw_mm
    out['pseudo_50pct']=fit_fold(train,inputs,settings,.5)[0]
    results.append(out)
z=pd.concat(results,ignore_index=True)
z.to_csv(ROOT/'temperature_held_predictions.csv',index=False,float_format='%.9g')
ms=['persistence','direct','same_arch_no_layer','real_layer_train_only','pseudo_50pct']
e=z[['temperature_C','site','passes']].copy()
for model in ms:e[model]=(z[model]-z.total_raw_mm)**2
n=e.groupby('passes').site.nunique()
summary=e.groupby('passes')[ms].mean().pow(.5).round(3)
summary.insert(0,'n_sites',n)
print(summary.to_string())
print('\nTemperature/site-specific signed errors at 10,000 passes (mm)')
t=z.loc[z.passes.eq(10000)]
print(t[['temperature_C','site']].join(t[ms].sub(t.total_raw_mm,axis=0)).round(3).to_string(index=False))
