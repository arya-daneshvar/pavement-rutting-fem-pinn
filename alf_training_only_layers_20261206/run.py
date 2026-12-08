#!/usr/bin/env python3
"""Reproduce binder-family-held-out training-only layer supervision."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.special import expit

ROOT=Path(__file__).resolve().parent
PG={'AC5':59.,'AC10':65.,'AC20':70.,'Novophalt':77.,'Styrelf':88.}
HORIZONS=[1000,5000,10000]
EPS=1e-6
REG=.01

def site_family_weights(a):
    nfamilies=a.binder_family.nunique()
    ns=a.groupby('binder_family').site.transform('nunique').to_numpy()
    nr=a.groupby('site').site.transform('size').to_numpy()
    return 1/np.sqrt(nfamilies*ns*nr)

def make_data(hide_layer=False, perturb_held=None):
    d=pd.read_csv(ROOT/'fhwa_2000_58C_raw.csv')
    assert d.temperature_C.eq(58).all() and not d.duplicated(['site','passes']).any()
    a=d.loc[d.passes.eq(500),['site','total_raw_mm','asphalt_raw_mm']].rename(columns={'total_raw_mm':'t0','asphalt_raw_mm':'a0'})
    b=d.loc[d.passes.eq(100),['site','total_raw_mm']].rename(columns={'total_raw_mm':'t100'})
    d=d.merge(a,on='site',validate='many_to_one').merge(b,on='site',validate='many_to_one')
    d=d.loc[(d.passes>=500)&(d.passes<=10000)&(d.t0>0)&(d.t100>0)&(d.total_raw_mm>0)].copy()
    d['level']=np.log(d.t0)
    d['early_growth']=np.log(d.t0/d.t100)
    d['pg']=d.binder_family.map(PG)
    assert d.pg.notna().all()
    return d

def fit_fold(train,test,features,weight,oracle=False):
    numeric=list(features)
    sites=train.drop_duplicates('site')
    mean=sites[numeric].mean().to_numpy()
    std=sites[numeric].std(ddof=0).to_numpy(copy=True)
    std[std<1e-12]=1.
    def X(frame):
        return np.column_stack([np.ones(len(frame)),(frame[numeric].to_numpy()-mean)/std])
    def Q(frame):
        return np.log(frame.passes.to_numpy()/500.)
    x,xt=X(train),X(test)
    q,qt=Q(train),Q(test)
    t0=train.t0.to_numpy()
    t=y=np.log(train.total_raw_mm.to_numpy()/t0)
    wt=site_family_weights(train)
    a=train.asphalt_raw_mm.to_numpy()
    has=np.isfinite(a)&(a>0)
    wa=site_family_weights(train.loc[has])
    ya=np.log(a[has]/t0[has])
    if weight:
        assert np.isfinite(ya).all()
    dim=x.shape[1]
    def pred(v,x,q,fixed=None):
        g=expit(x@v[:dim]) if fixed is None else fixed
        A=g*np.exp(q*v[-2])
        B=(1.-g)*np.exp(q*v[-1])
        return A+B,A,g
    def obj(v):
        T,A,_=pred(v,x,q)
        r=[wt*(np.log(T)-y), np.sqrt(REG)*v[1:dim]]
        if weight:
            r.append(np.sqrt(weight)*wa*(np.log(np.maximum(A[has],EPS))-ya))
        return np.concatenate(r)
    candidates=[]
    for anchor in [-1.2,0.,1.2]:
        for p,b in [(0.15,.65),(.65,.15),(.35,.35)]:
            ini=np.r_[anchor,np.zeros(dim-1),p,b]
            s=least_squares(obj,ini,bounds=(np.r_[np.full(dim,-8.),0.,0.],np.r_[np.full(dim,8.),2.,2.]),max_nfev=500)
            assert s.success
            candidates.append(s)
    best=min(candidates,key=lambda s:s.cost)
    if oracle:
        fixed=np.clip(test.a0.to_numpy()/test.t0.to_numpy(),EPS,1-EPS)
    else:
        fixed=None
    T,A,G=pred(best.x,xt,qt,fixed)
    return T*test.t0.to_numpy(),A*test.t0.to_numpy(),G

def direct(train,test,features):
    sites=train.drop_duplicates('site')
    m=sites[list(features)].mean().to_numpy()
    s=sites[list(features)].std(ddof=0).to_numpy(copy=True)
    s[s<1e-12]=1.
    def z(n):
        q=np.log(n.passes.to_numpy()/500.)
        return np.column_stack([np.ones(len(n)),(n[list(features)].to_numpy()-m)/s])*q[:,None]
    w=site_family_weights(train)
    y=np.log(train.total_raw_mm/train.t0).to_numpy()
    zz=z(train)*w[:,None]
    ridge=np.diag([0.]+[REG]*len(features))
    b=np.linalg.solve(zz.T@zz+ridge,zz.T@(y*w))
    return test.t0.to_numpy()*np.exp(z(test)@b)

def predict(data,variant,features,check_mask=True):
    preds=[]
    models={'same_arch_no_layer':0.,'aux_layer_0.1':.1,'aux_layer_0.5':.5,'aux_layer_2.0':2.,'oracle_measured_layer':.5}
    for fam in sorted(data.binder_family.unique()):
        tr=data.loc[data.binder_family.ne(fam)].copy()
        ev=data.loc[data.binder_family.eq(fam)&data.passes.isin([500]+HORIZONS)].copy()
        assert not set(tr.site)&set(ev.site)
        hide=ev.drop(columns=['asphalt_raw_mm','a0','total_raw_mm']).copy()
        evalout=ev[['site','binder_family','passes','total_raw_mm','asphalt_raw_mm','t0','a0']].copy()
        evalout['variant']=variant
        z=direct(tr,hide,features)
        evalout['persistence_total']=hide.t0
        evalout['direct_total']=z
        seen=tr.loc[tr.passes.eq(500)].copy()
        seen['share']=seen.asphalt_raw_mm/seen.t0
        evalout['donor_mean_share']=seen.groupby('binder_family').share.mean().mean()
        for name,w in models.items():
            oracle=name.startswith('oracle')
            pred=fit_fold(tr,ev if oracle else hide,features,w,oracle)
            for lab,v in zip(['total','asphalt','share'],pred):
                evalout[name+'_'+lab]=v
        preds.append(evalout)
    p=pd.concat(preds,ignore_index=True)
    return p

def score(p):
    def rmse(g,err):
        return np.sqrt(g.assign(err=err).groupby('binder_family').err.mean().mean())
    rows=[]
    models=['persistence','direct','same_arch_no_layer','aux_layer_0.1','aux_layer_0.5','aux_layer_2.0','oracle_measured_layer']
    for (v,h),g in p.groupby(['variant','passes']):
        for m in models:
            if h!=500:
                for t in ['total','asphalt']:
                    if m+'_'+t not in g or (m=='same_arch_no_layer' and t=='asphalt'):continue
                    gg=g.dropna(subset=[t+'_raw_mm']); er=(gg[m+'_'+t]-gg[t+'_raw_mm'])**2
                    rows.append([v,h,m,t,len(gg),gg.binder_family.nunique(),rmse(gg,er)])
            elif m in ['aux_layer_0.1','aux_layer_0.5','aux_layer_2.0']:
                for name in [m+'_share']+(['donor_mean_share'] if m=='aux_layer_0.5' else []):
                    gg=g.dropna(subset=['a0']); er=(gg[name]-gg.a0/gg.t0)**2
                    rows.append([v,h,name,'origin_asphalt_share_fraction',len(gg),gg.binder_family.nunique(),rmse(gg,er)])
    return pd.DataFrame(rows,columns=['variant','passes','model','target','n_sites','n_families','family_balanced_rmse'])

def main():
    arg=argparse.ArgumentParser()
    arg.add_argument('--output',type=Path,default=ROOT)
    opts=arg.parse_args()
    opts.output.mkdir(parents=True,exist_ok=True)
    d=make_data()
    s=(d.groupby('site').binder_family.nunique())
    assert s.eq(1).all()
    pp=pd.concat([predict(d,'surface_only_inputs',('level','early_growth')),predict(d,'surface_plus_known_continuous_pg',('level','early_growth','pg'))],ignore_index=True)
    assert not pp.duplicated(['site','variant','passes']).any()
    pp.to_csv(opts.output/'held_predictions.csv',index=False,float_format='%.9g')
    sc=score(pp)
    sc.to_csv(opts.output/'scores.csv',index=False,float_format='%.9g')
    print(sc.to_string(index=False))

if __name__=='__main__':main()
