from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
H=Path(__file__).resolve().parent
R=H.parent
sys.path.insert(0,str(R/'mnroad_cell235_fem_20261128'))
from data import X,STATIONS,remove_datum,rut_operator,DEFAULT_DATA,ANCHOR
from replay import paired,fit_models
D=R/'mnroad_cell235_dynamic_20261205'
F=D/'rut'
def sensor_audit():
    inventory=pd.read_csv(D/'final_results/pass_inventory.csv').set_index('file')
    meta=pd.read_excel(DEFAULT_DATA/'MnROAD 235 - Sensor Locations.xlsx').set_index('SENSOR_ID')
    rows=[]
    for filename,r in inventory.iterrows():
        path,=list((DEFAULT_DATA/'Dynamic Data').rglob(filename))
        raw=pd.read_csv(path,skiprows=2)
        stamp=pd.to_datetime(raw.pop('Time'),format='%m/%d/%Y %H:%M:%S.%f')
        t=(stamp-stamp.iloc[0]).dt.total_seconds().to_numpy()
        assert len(t)==r.samples
        for ch in raw:
            m=meta.loc[ch]
            # Relative to PG001, last axle position at the local sensor.
            pos=(m.STATION_FT-meta.loc['235PG001','STATION_FT'])*.3048
            end=r.first_axle_s+(sum([204.5,54.5,405,50])*.0254+pos)/(r.speed_kmh/3.6)
            valid=r.timing_pass and r.pg_pair_r>=.70
            v=raw[ch];pre=v[t<.2];tail=v[t>t[-1]-.2]
            rows.append(dict(file=filename,sensor=ch,depth_in=m.SENSOR_DEPTH_IN,ignore=m.IGNORE_SENSOR,
                        duration_s=t[-1],post_axle_s=t[-1]-end if valid else np.nan,
                        initial_raw=pre.median(),pre_raw_span=pre.max()-pre.min(),
                        end_minus_initial_raw=tail.median()-pre.median(),tail_raw_span=tail.max()-tail.min()))
    pd.DataFrame(rows).to_csv(H/'sensor_windows.csv',index=False)
def main():
    sensor_audit()
    obs=pd.read_csv(F/'full_timeline_profiles.csv').query("model=='Persistence'")
    records=[dict(day=pd.Timestamp(day),station=s,z=g.sort_values('x_m').actual_mm.to_numpy())
             for (day,s),g in obs.groupby(['day','station'])]
    dates=pd.DatetimeIndex(sorted({r['day'] for r in records}))
    daily=pd.read_csv(F/'daily_forcing.csv',index_col=0,parse_dates=True)
    idx=daily.index.get_indexer(dates)-1
    bank=np.load(F/'truck_kernels.npz')
    assert np.array_equal(bank['station'],STATIONS)
    kernel=remove_datum(np.array([[np.interp(X,bank['x_m'],z) for z in k] for k in bank['elevation_mm']]))
    kernel/=np.sqrt(np.mean(kernel**2))
    mod=pd.read_csv(F/'fwd_moduli.csv').query("lane=='Inside'").sort_values('station').bound_scale.to_numpy()
    profiles=[]; fits=[]; exported=None; full=[]
    for cutoff in dates[1:-1]:
        fit,test=paired(records,dates,cutoff)
        i,j,s,y=map(np.asarray,zip(*fit))
        for scenario in ['logged','passes_only','stiffness_shrink']:
            k=kernel.copy()
            if scenario=='stiffness_shrink':
                # Scale every layer modulus at a station by the same factor.
                # Linear elasticity and stress/E flow give exact inverse scaling.
                k*=np.sqrt(mod/np.median(mod))[:,None,None]
            w=daily[['exposure_5','exposure_20','exposure_35']].to_numpy().copy()
            if scenario=='passes_only':
                w*=np.divide(daily.passes.to_numpy(),w.sum(1),out=np.zeros(len(w)),where=w.sum(1)>0)[:,None]
            w/=w[:idx[dates.get_loc(cutoff)]+1].sum()
            cum=w.sum(1).cumsum()
            fractions=np.divide(w,w.sum(1)[:,None],out=np.zeros_like(w),where=w.sum(1)[:,None]>0)
            designs={}
            for p in np.round(np.arange(.1,1.001,.05),2):
                step=np.diff(cum**p,prepend=0)
                unit=np.einsum('dt,stx->dsx',np.cumsum(fractions*step[:,None],axis=0)[idx],k)
                v=unit[j,s]-unit[i,s]
                for group in ['all',*sorted(set(j))]:
                    mask=np.ones(len(j),bool) if group=='all' else j==group
                    a=max(0,(v[mask]*y[mask]).sum()/(v[mask]**2).sum())
                    score=np.mean((a*v[mask]-y[mask])**2)**.5
                    fits.append(dict(cutoff=cutoff.date(),scenario=scenario,interval=str(group),p=p,scale=a,profile_rmse=score))
                    if group=='all': designs[p]=(score,a,unit)
            best=min(designs,key=lambda p:designs[p][0])
            local=[f for f in fits if f['cutoff']==cutoff.date() and f['scenario']==scenario and f['interval']!='all']
            minima=pd.DataFrame(local).sort_values('profile_rmse').groupby('interval').first().p
            linear=pd.DataFrame(local).query('p==1').set_index('interval').profile_rmse
            minimum=pd.DataFrame(local).groupby('interval').profile_rmse.min()
            distinguishable=((linear-minimum)>1e-10).all()
            chosen=best if distinguishable and len(minima)>=2 and minima.max()<1 and minima.max()-minima.min()<=.100001 else 1.
            if cutoff==ANCHOR and scenario=='logged':exported=chosen
            models={'Persistence':0*designs[1][2],'Unit linear':designs[1][2],
                    'Exposure proportional':designs[1][1]*designs[1][2],
                    'Profiled hardening':designs[best][1]*designs[best][2]}
            if scenario=='logged':
                old,_,_,_=fit_models(k,w,idx,fit,neural=False)
                models['Legacy hardening']=old['FEM hardening']
            for ii,jj,ss,rec,prev in test:
                for name,field in models.items():
                    z=prev['z']+field[jj,ss]-field[ii,ss]
                    if scenario=='logged':
                        full.append(pd.DataFrame(dict(cutoff=cutoff,day=dates[jj],station=STATIONS[ss],model=name,
                            x=X,anchor=prev['z'],observed=rec['z'],predicted=z)))
                    delta=z-rec['z']; pred=rut_operator(z); actual=rut_operator(rec['z'])
                    profiles.append(dict(cutoff=cutoff.date(),day=dates[jj].date(),station=STATIONS[ss],scenario=scenario,
                        model=name,profile_mse=np.mean(delta**2),profile_mae=np.abs(delta).mean(),profile_bias=delta.mean(),
                        rut_mse=np.mean((pred-actual)**2),rut_mae=np.abs(pred-actual).mean(),rut_bias=np.mean(pred-actual),
                        pred_inner=pred[0],pred_outer=pred[1],obs_inner=actual[0],obs_outer=actual[1]))
    pd.concat(full).to_csv(H/"mn_profiles.csv.gz",index=False)
    df=pd.DataFrame(profiles);df.to_csv(H/'mn_station_dates.csv',index=False)
    for key,label in [(['day'],'date'),(['station'],'station'),([],'overall')]:
        t=df.groupby(['cutoff','scenario','model']+key)[['profile_mse','rut_mse']].mean()**.5
        t.set_axis(['profile_rmse','rut_rmse'],axis=1).to_csv(H/f'mn_{label}.csv')
    pd.DataFrame(fits).to_csv(H/'parameter_profile.csv',index=False)
    (H/'transfer.json').write_text(json.dumps({'p':float(exported),'gain':'LTPP unit reference only'}))
if __name__=='__main__':main()
