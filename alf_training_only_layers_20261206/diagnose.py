"""Post-pilot ablation: does real pairing beat a pseudo-layer target? Descriptive, same benchmark."""
from itertools import product
import numpy as np
import pandas as pd
from run import ROOT, make_data, fit_fold, HORIZONS

features=('level','early_growth')
d=make_data()
orig=pd.read_csv(ROOT/'held_predictions.csv').query("variant == 'surface_only_inputs'").copy()
s=orig.loc[orig.passes.isin(HORIZONS)].copy()
parts=[]
for fam in sorted(s.binder_family.unique()):
    tr=d[d.binder_family.ne(fam)].copy()
    te=d[d.binder_family.eq(fam)&d.passes.isin(HORIZONS)].drop(columns=['asphalt_raw_mm','a0','total_raw_mm'])
    base=tr[tr.passes.eq(500)].copy()
    base['share']=base.asphalt_raw_mm/base.t0
    share=base.groupby('binder_family').share.mean().mean()
    rows=te[['site','passes']].copy()
    for name,v in [('pseudo_mean_share',share),('pseudo_half_share',.5)]:
        tt=tr.copy()
        tt['asphalt_raw_mm']=v*tt.total_raw_mm
        tt['a0']=v*tt.t0
        rows[name+'_total']=fit_fold(tt,te,features,.5)[0]
    parts.append(rows)
s=s.merge(pd.concat(parts),on=['site','passes'],validate='one_to_one')
model=['persistence_total','direct_total','same_arch_no_layer_total','aux_layer_0.5_total','pseudo_mean_share_total','pseudo_half_share_total']
for m in model:
    s[m+'_mse']=(s[m]-s.total_raw_mm)**2
cols=[m+'_mse' for m in model]
z=s.groupby(['passes','binder_family'])[cols].mean()
z.to_csv(ROOT/'family_mse.csv',float_format='%.9g')
print('RMSE by horizon (mm)')
print(z.groupby('passes').mean().pow(.5).round(3).to_string())
print('\nEqual-family difference (true auxiliary minus direct), exact enumerated resamples; descriptive only')
for h,g in z.groupby(level=0):
    n=len(g)
    indices=np.asarray(list(product(range(n),repeat=n)))
    w=g[['aux_layer_0.5_total_mse','direct_total_mse']].to_numpy()
    dr=np.sqrt(w[indices].mean(axis=1))
    dt=dr[:,0]-dr[:,1]
    print(h, 'n_families',n, 'wins',int(np.sum(w[:,0]<w[:,1])), 'bootstrap_2.5_97.5',np.round(np.quantile(dt,[.025,.975]),3))
