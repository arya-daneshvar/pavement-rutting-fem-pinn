"""Recorded exposure and transparent air-temperature proxy, no rut outcomes."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
P=Path(__file__).resolve().parent

def main():
 t=pd.read_csv(P/'inputs/daily_traffic.csv',parse_dates=['date']).set_index('date')
 dates=pd.date_range(t.index.min(),t.index.max())
 f=t.reindex(dates);f.index.name='date'
 f['traffic_record_present']=f.FLEXIBLE_ESALS.notna()
 f['dN']=f.FLEXIBLE_ESALS.fillna(0.)
 if (f.dN<0).any():raise ValueError('negative exposure')
 f['N']=f.dN.cumsum()
 w=pd.read_csv(P/'weather_daily.csv',parse_dates=['date'])
 temp=w.pivot(index='date',columns='LOCATION',values='temp_c').reindex(dates)
 count=w.pivot(index='date',columns='LOCATION',values='count').reindex(dates)
 f['air_c']=np.nan;f['weather_source']='missing'
 for source in ['AW','CR','NW','SE']:
  mask=f.air_c.isna()&temp[source].notna()
  f.loc[mask,'air_c']=temp.loc[mask,source]
  f.loc[mask,'weather_source']=source
  f.loc[mask,'weather_samples']=count.loc[mask,source]
 # Fit missing-weather climatology only to calibration-period station readings.
 known=f[(f.index<='1996-12-31')&f.air_c.notna()]
 climatology=known.groupby(known.index.month).air_c.mean()
 missing=f.air_c.isna()
 f.loc[missing,'air_c']=[climatology[d.month] for d in f.index[missing]]
 f.loc[missing,'weather_source']='calibration_month_climatology'
 checks=[]
 for name in ['calibration_surveys','evaluation_schedule']:
  s=pd.read_csv(P/'inputs'/f'{name}.csv',parse_dates=['date'])
  for r in s.itertuples():
   calculated=float(f.loc[r.date,'N']);checks.append(dict(section=r.section,date=str(r.date.date()),survey_ESAL=r.N,daily_sum_ESAL=calculated,difference=calculated-r.N))
 a=pd.DataFrame(checks);a.to_csv(P/'inputs/TRAFFIC_RECONCILIATION.csv',index=False)
 if a.difference.abs().max()!=0:raise ValueError('cumulative traffic mismatch')
 f[['dN','N','traffic_record_present','air_c','weather_source','weather_samples']].to_csv(P/'inputs/forcing_daily.csv')
 audit=dict(daily_exposure_matches_every_survey=True,surveys_checked=len(a),date_start=str(f.index.min().date()),date_end=str(f.index.max().date()),missing_traffic_calendar_days=int((~f.traffic_record_present).sum()),traffic_gap_handling='zero recorded exposure; not asserted measured zero traffic',weather_priority=['AW','CR','NW','SE'],weather_imputation='calendar-month mean of available calibration-period temperatures',weather_imputed_days=int(missing.sum()),weather_imputed_ESAL_share=float(f.loc[missing,'dN'].sum()/f.dN.sum()),weather_low_sample_days=int((f.weather_samples<12).sum()),station_codes_not_asserted_colocated_with_test_cell=True,air_temperature_is_not_pavement_temperature=True)
 (P/'inputs/FORCING_AUDIT.json').write_text(json.dumps(audit,indent=2));print(json.dumps(audit,indent=2))

def weights(cfg,offset=10.,constant=False):
 f=pd.read_csv(P/'inputs/forcing_daily.csv',parse_dates=['date'])
 knots=np.array(cfg['E_temperatures_c']);T=np.full(len(f),21.1) if constant else f.air_c.to_numpy()+offset
 raw=T.copy();T=np.clip(T,knots[0],knots[-1]);hi=np.clip(np.searchsorted(knots,T,side='right'),1,len(knots)-1);lo=hi-1
 frac=(T-knots[lo])/(knots[hi]-knots[lo]);dp=(f.N.to_numpy()/1e6)**cfg['b']-((f.N-f.dN).to_numpy()/1e6)**cfg['b']
 # Define the reduced kernel by piecewise-linear interpolation of its
 # measured-temperature basis. Temperature slope is constant within a day.
 thermal=np.exp(cfg['gamma_per_c']*(T-21.1));increments=np.zeros((len(f),len(knots)))
 increments[np.arange(len(f)),lo]=dp*thermal*(1-frac)
 increments[np.arange(len(f)),hi]+=dp*thermal*frac
 cumulative=np.cumsum(increments,axis=0)
 support=cfg['lab_repeat_temp_support_c'];active=f.dN.to_numpy()>0
 audit=dict(offset_c=offset,constant_reference_temperature=constant,temperature_clipped_ESAL_share=float(f.loc[raw!=T,'dN'].sum()/f.dN.sum()),outside_repeat_lab_temperature_ESAL_share=float(f.loc[(T<support[0])|(T>support[1]),'dN'].sum()/f.dN.sum()),power_telescope_error=float(abs(dp.sum()-(f.N.iloc[-1]/1e6)**cfg['b'])),zero_recorded_exposure_increments_max=float(np.max(abs(increments[~active]))) if (~active).any() else 0.,all_weights_nonnegative=bool((increments>=0).all()),clock='recorded equivalent axles, not seconds',kernel_interpolation='piecewise linear in measured laboratory temperature knots; explicit reduced-model definition')
 return f,cumulative,audit

if __name__=='__main__':main()
