"""Check whether the fake auxiliary split improves the surface-only baseline in a second experiment."""
from run import ROOT, fit_fold, direct, site_family_weights
import numpy as np
import pandas as pd
d=pd.read_csv(ROOT/'fhwa_2012_64C_curves.csv').rename(columns={'lane':'site','rut_depth_mm':'total_raw_mm','passes':'passes_actual'})
heldpass=1000.
a=d.loc[d.passes_actual.eq(heldpass),['site','total_raw_mm']].rename(columns={'total_raw_mm':'t0'})
d=d.merge(a,on='site',validate='many_to_one')
assert d.site.nunique()==11 and d.binder_family.nunique()==6
d=d[d.passes_actual.between(heldpass,25000)].copy()
d['passes']=500*d.passes_actual/heldpass  # map the 1,000-pass origin to the common model's 500.
d['level']=np.log(d.t0)
d['asphalt_raw_mm']=.5*d.total_raw_mm  # deliberately not physical, no measured layer used.
Z=('level','thickness_mm')
ps=[]
for g,t in d.loc[d.passes_actual.gt(heldpass)].groupby('binder_family'):
    tr=d[d.binder_family.ne(g)]
    assert not set(tr.site)&set(t.site)
    out=t[['binder_family','site','passes_actual','total_raw_mm']].copy()
    e=t.drop(columns=['total_raw_mm','asphalt_raw_mm'])
    w=site_family_weights(tr)**2
    x=np.log(tr.passes/500)
    y=np.log(tr.total_raw_mm/tr.t0)
    slope=(w*x*y).sum()/(w*x*x).sum()
    out['persistence']=t.t0
    out['shared_exponent']=e.t0*np.exp(slope*np.log(e.passes/500))
    out['direct_covariates']=direct(tr,e,Z)
    out['same_arch_no_layer']=fit_fold(tr,e,Z,0.)[0]
    out['pseudo_half_share']=fit_fold(tr,e,Z,.5)[0]
    ps.append(out)
p=pd.concat(ps,ignore_index=True)
assert len(p)==45
p.to_csv(ROOT/'newer_campaign_held_predictions.csv',index=False,float_format='%.9g')
models=['persistence','shared_exponent','direct_covariates','same_arch_no_layer','pseudo_half_share']
err=(p[models].sub(p.total_raw_mm,axis=0)**2)
err['site']=p.site
err['binder_family']=p.binder_family
print('Second ALF campaign, total-rut RMSE on 45 held-out observations / 11 curves / 6 binder groups')
print(err.groupby(['binder_family','site'])[models].mean().groupby('binder_family').mean().mean().pow(.5).round(3).to_string())
