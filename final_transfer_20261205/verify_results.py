from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
import torch,joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matched import RutNet,SEEDS,tensor
from mnroad import rut_operator,H,R,F
def main():
    torch.set_num_threads(1)
    frame=pd.read_csv(H/'paired.csv.gz')
    metrics=[];contrasts=[];checks=[]
    for (setting,mode),g in frame.groupby(['setting','mode']):
        root=H/setting/mode
        d=pd.read_csv(root/'inputs.csv',float_precision='round_trip')
        expected=g.pivot(index='row_id',columns='model',values='prediction_mm').loc[d.row_id]
        assert expected.notna().all().all()
        anchor=d[['anchor_left','anchor_right']].to_numpy()
        arrays=list(map(tensor,[anchor,d[['fem_left','fem_right']],d.count_origin,d.count_target,d.assumed_T_F/100]))
        if mode=='anchored':
            assert (d.anchor_date<=d.origin_date).all()
            assert np.allclose(g.observed_change-g.predicted_change,g.Y_mm-g.prediction_mm)
        else:assert (anchor==0).all()
        for label in ['Generic','MnROAD']+(['Data-only MLP'] if setting=='origin' else []):
            folder=root/label if label!='Data-only MLP' else root
            tag='PINN' if label!='Data-only MLP' else label
            predictions=[]
            for seed in SEEDS:
                ck=torch.load(folder/f'{tag}_{seed}.pt',weights_only=True)
                median=np.array(ck['median']); raw=d[ck['columns']].to_numpy()
                if mode=='cold_start':assert not any('anchor' in c or 'prior_' in c for c in ck['columns'])
                x=tensor(np.clip((np.where(np.isfinite(raw),raw,median)-median)/ck['scale'],-6,6))
                net=RutNet(x.shape[1],tag=='PINN');net.load_state_dict(ck['state_dict'])
                with torch.no_grad():predictions.append(net(x,*arrays).clamp(min=0).numpy())
            diff=np.max(abs(np.mean(predictions,axis=0).max(1)-expected[label]))
            assert diff<1e-5
            checks.append([setting,mode,label,float(diff)])
        if setting=='origin':
            cols,tree=joblib.load(root/'tree.joblib')
            assert np.allclose(expected['Boosted trees'],np.maximum(0,anchor.max(1)+tree.predict(d[cols])))
        e=g.prediction_mm-g.Y_mm
        for role,h in g.assign(sq=e**2,ab=e.abs(),bias=e).groupby('evaluation_role'):
            q=h.groupby(['physical_id','model'])[['sq','ab','bias']].mean()
            balanced=q.groupby('model').mean()
            wide=q.sq.unstack()
            ids=np.random.default_rng(20261205).integers(len(wide),size=(10000,len(wide)))
            boots=np.sqrt(wide.to_numpy()[ids].mean(1))
            for name,row in balanced.iterrows():
                v=h[h.model==name]
                weights=1/v.groupby('physical_id').row_id.transform('size')
                independent=[np.average(val,weights=weights) for val in (v.sq,v.ab,v.bias)]
                assert np.allclose(independent,row)
                metrics.append([setting,mode,role,name,len(v),len(wide),row.sq**.5,row.ab,row.bias])
            for name in ['MnROAD','Generic','Frozen shape']:
                for other in ['Generic','Data-only MLP','Boosted trees','Persistence']:
                    if other not in wide or name==other:continue
                    delta=boots[:,wide.columns.get_loc(name)]-boots[:,wide.columns.get_loc(other)]
                    contrasts.append([setting,mode,role,name,other,balanced.loc[name,'sq']**.5-balanced.loc[other,'sq']**.5,*np.quantile(delta,[.025,.975])])
    metrics=pd.DataFrame(metrics,columns='setting mode role model rows sections RMSE MAE bias'.split())
    metrics.to_csv(H/'scores.csv',index=False)
    pd.DataFrame(contrasts,columns='setting mode role model comparator delta low high'.split()).to_csv(H/'contrasts.csv',index=False)
    profiles=pd.read_csv(H/'mn_profiles.csv.gz')
    scored=pd.read_csv(H/'mn_station_dates.csv').query("scenario=='logged'").set_index(['cutoff','day','station','model'])
    for key,group in profiles.groupby(['cutoff','day','station','model']):
        row=scored.loc[key]
        assert np.isclose(np.mean((group.predicted-group.observed)**2),row.profile_mse)
        assert np.isclose(np.mean((rut_operator(group.predicted.to_numpy())-rut_operator(group.observed.to_numpy()))**2),row.rut_mse)
    old=pd.read_csv(F/'profile_predictions.csv')
    cols=['day','station','model','x_m']
    mainprofiles=profiles.query("cutoff=='2018-10-30'").rename(columns={'x':'x_m'}).copy()
    mainprofiles.model=mainprofiles.model.replace({'Legacy hardening':'FEM hardening','Exposure proportional':'FEM linear'})
    comp=old.query("run=='main'").merge(mainprofiles,on=cols,validate='one_to_one')
    assert len(comp)==3*24*181 and np.max(abs(comp.predicted-comp.predicted_mm))<1e-5
    (H/'verification.json').write_text(json.dumps(dict(checkpoint_errors_mm=checks,old_mn_replayed_points=len(comp),
        max_old_mn_error=float(np.max(abs(comp.predicted-comp.predicted_mm))),verified_metrics=len(metrics)),indent=2))
    fig,axs=plt.subplots(1,2,figsize=(9,4.2),layout='constrained')
    for ax,mode in zip(axs,['anchored','cold_start']):
        v=metrics.query("setting=='section' and mode==@mode and role=='section_holdout'").set_index('model')
        names=[n for n in ['Persistence','Data-only MLP','Boosted trees','Generic','MnROAD','Frozen shape'] if n in v.index]
        vals=v.loc[names,'RMSE']
        bars=ax.barh(names,vals,color=['#177979' if n=='MnROAD' else '#8498ac' for n in names])
        ax.bar_label(bars,fmt='%.2f',padding=3);ax.invert_yaxis();ax.set_xlim(0,1.2*max(vals))
        ax.set_xlabel('Section-balanced RMSE (mm)');ax.set_title('Prior survey' if mode=='anchored' else 'Cold start')
    fig.suptitle('LTPP held-out physical sections · 66 surveys on 18 roads')
    fig.savefig(H/'heldout.png',dpi=170)
if __name__=='__main__':main()
