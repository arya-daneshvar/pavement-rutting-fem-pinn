"""Screen processed MnROAD ALPS data for candidate campaigns; not a forecast or a repeatability estimate."""
from pathlib import Path
import pandas as pd, numpy as np
ROOT=Path(__file__).resolve().parent.parent
OUT=Path(__file__).resolve().parent
CAT=ROOT/'observability_test_20261206/mnroad_lvr_catalog.csv'
RAW=ROOT/'mnroad_rutting_fem_20261117/raw/FIELD_RUTTING_ALPS_MV.csv'
cat=pd.read_csv(CAT).set_index('SECTION_ID')
ids=cat.loc[(cat.alps_processed_dates>=3)&(cat.strain_ids>0)&(cat.soil_pressure_ids>0)].index
d=pd.read_csv(RAW, low_memory=False)
keep=['SECTION_ID','DAY','HOUR_MIN_SEC','STATION','WHEELPATH','RUT_IN','ESALS']
d=d.loc[d.SECTION_ID.isin(ids)&d.MEASUREMENT_TYPE.eq('Rutting')&d.WHEELPATH.isin(['Inside','Outside']),keep].copy()
d['date']=pd.to_datetime(d.DAY,format='%m/%d/%y %H:%M:%S',errors='coerce')
assert d.date.notna().all()
d=d.dropna(subset=['STATION','RUT_IN'])
d=d.loc[d.RUT_IN.ge(0)].drop_duplicates()
d['mm']=d.RUT_IN*25.4
k=['STATION','WHEELPATH']
rows=[]; summary=[]
for s,g in d.groupby('SECTION_ID'):
  date_to=pd.Series(dict(tuple(g.groupby('date')))).to_dict()
  dates=sorted(date_to)
  overlaps=0
  for day, gg in date_to.items():
    delta=gg.groupby(k).agg(n=('HOUR_MIN_SEC','nunique'),lo=('mm','min'),hi=('mm','max'))
    overlaps+=int((delta.n>=2).sum())
  daily=g.groupby(['date']+k).mm.median().unstack('date')
  for p,q in zip(dates,dates[1:]):
    pair=daily[[p,q]].dropna()
    if pair.empty: continue
    delta=pair[q]-pair[p]
    if len(pair)<8 or len(pair.reset_index().STATION.unique())<4: continue
    bywheel=delta.groupby(level='WHEELPATH').median()
    ea,eb=[date_to[t].ESALS.dropna().unique() for t in [p,q]]
    de=float(eb[0]-ea[0]) if len(ea)==len(eb)==1 else np.nan
    rows.append(dict(section=s,start=p.date(),end=q.date(),days=(q-p).days,n_keys=len(pair),n_stations=pair.reset_index().STATION.nunique(),median_signed_mm=delta.median(),median_abs_mm=delta.abs().median(),inside_mm=bywheel.get('Inside'),outside_mm=bywheel.get('Outside'),esal_change=de))
  r=[x for x in rows if x['section']==s]
  eligible=[x for x in r if 90<=x['days']<=450]
  summary.append(dict(section=s,surveys=len(dates),days_spanned=(dates[-1]-dates[0]).days,matched_intervals=len(r),matched_90_to_450_day_intervals=len(eligible),median_interval_absolute_mm=np.median([x['median_abs_mm'] for x in eligible]) if eligible else np.nan,intervals_both_wheelpaths_median_growth_gt_1mm=sum(all(v is not None and np.isfinite(v) and v > 1 for v in (x['inside_mm'],x['outside_mm'])) for x in eligible),intervals_positive_consistent_esal_delta=sum(x['esal_change']>0 for x in eligible),same_day_station_wheelpath_keys_multiple_timestamps=overlaps,soil_water_depths=cat.loc[s,'soil_water_content_depth_count'],laboratory_dynamic_modulus_rows=cat.loc[s,'dynamic_modulus_rows']))
pd.DataFrame(rows).to_csv(OUT/'mnroad_matched_intervals.csv',index=False,float_format='%.5g')
z=pd.DataFrame(summary);z.to_csv(OUT/'mnroad_screen.csv',index=False,float_format='%.5g')
print(z.to_string(index=False))
