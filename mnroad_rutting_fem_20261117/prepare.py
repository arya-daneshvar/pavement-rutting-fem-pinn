"""Build provenance-preserving inputs; field test depths are isolated from fitting."""
from pathlib import Path
import json, subprocess, hashlib
import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear

HERE=Path(__file__).resolve().parent
SECTIONS=['16-D-1990','17-D-1990','18-D-1990','22-D-1990']
FMT='%m/%d/%y %H:%M:%S'
def read(t):return pd.read_csv(HERE/'raw'/f'{t}.csv',low_memory=False)
def write(name,obj): (HERE/name).write_text(json.dumps(obj,indent=2,allow_nan=False))

def weather():
 p=HERE/'weather_daily.csv'
 if p.exists():return pd.read_csv(p,parse_dates=['date'])
 db=HERE.parent/'01 - LTPP/MnROAD_Complete_Data/MnROAD_Complete_Data_2026/MnROAD_2026.accdb 2'
 selected=HERE/'weather_selected.csv'
 if not selected.exists():
  query=HERE/'weather.sql'
  query.write_text("SELECT LOCATION, DAY, AIR_TEMP_DEG_C FROM WEATHER_MNROAD_RAW_MV WHERE DAY >= '1994_01_01' AND DAY <= '1999_12_31';\n")
  subprocess.run(['mdb-sql','-P','-F','-d',',','-i',str(query),'-o',str(selected),str(db)],check=True)
 chunks=[];total=0
 for a in pd.read_csv(selected,chunksize=100000):
  total+=len(a)
  a['date']=pd.to_datetime(a.DAY,format='%Y_%m_%d',errors='raise')
  # DAY is a character field; inspect actual strings before falling back.
  a=a[(a.date>='1994-01-01')&(a.date<='1999-12-31')].copy()
  a['temp']=pd.to_numeric(a.AIR_TEMP_DEG_C,errors='coerce')
  a=a[a.temp.between(-55,55)]
  chunks.append(a.groupby(['LOCATION','date']).temp.agg(['sum','count']).reset_index())
 a=pd.concat(chunks).groupby(['LOCATION','date'])[['sum','count']].sum().reset_index()
 a['temp_c']=a['sum']/a['count'];a.to_csv(p,index=False)
 write('WEATHER_EXTRACTION.json',dict(source_table='WEATHER_MNROAD_RAW_MV',selected_rows_read=total,selection='1994_01_01 through 1999_12_31 inclusive',method='MDB Tools SELECT three named columns; original database read-only',selected_csv_sha256=hashlib.sha256(selected.read_bytes()).hexdigest(),retained_daily_rows=len(a),locations=a.LOCATION.unique().tolist(),physical_validity_filter_c=[-55,55]))
 return a

def main():
 out=HERE/'inputs';out.mkdir(exist_ok=True)
 sec=read('SECTIONS_MV').set_index('SECTION_ID');layers=read('SECTION_LANE_LAYERS_MV');events=read('SECTION_TIMELINE_MV')
 r=read('FIELD_RUTTING_MV');r['date']=pd.to_datetime(r.DATE_OF_TEST,format=FMT)
 repeated=read('MAT_HMA_REPEATED_PERM_DEFRM_MV');dyn=read('MAT_HMA_DYNAMIC_MODULUS_TST_MV');agg=read('MAT_AGG_RESILIENT_MODULUS_MV')
 configs=[];surveys=[];station_rows=[];ledger=[]
 for s in SECTIONS:
  e=events[events.SECTION_ID==s].copy();e['date']=pd.to_datetime(e.EVENT_DATE,format=FMT)
  ee=e[e.EVENT_DESCRIPTION.str.contains('pit|patch|level|overlay|rehab',case=False)]
  stop=min(pd.to_datetime(sec.loc[s].SECTION_END_DATE,format=FMT),ee.date.min())
  a=r[(r.SECTION_ID==s)&(r.date<stop)].copy()
  a=a[a.STRAIGHT_EDGE_LWP_DEPTH_IN.notna()&a.STRAIGHT_EDGE_RWP_DEPTH_IN.notna()]
  a=a[(a.STRAIGHT_EDGE_LWP_DEPTH_IN>=0)&(a.STRAIGHT_EDGE_RWP_DEPTH_IN>=0)]
  panel=sorted(a[a.date==a.date.min()].STATION.unique().tolist())
  a=a[a.STATION.isin(panel)]
  keys=['date','STATION'];vv=['STRAIGHT_EDGE_LWP_DEPTH_IN','STRAIGHT_EDGE_RWP_DEPTH_IN']
  if a.groupby(keys)[vv].nunique().max().max()>1:raise ValueError('conflicting station duplicates')
  a=a.drop_duplicates(keys)
  for date,b in a.groupby('date'):
   if sorted(b.STATION.unique())!=panel:continue
   if b.ESALS.nunique()!=1:raise ValueError('conflicting survey exposure')
   lr=b[vv].mean().to_numpy()*25.4
   split='calibration' if date<=pd.Timestamp('1996-12-31') else 'evaluation'
   surveys.append(dict(section=s,date=date.strftime('%Y-%m-%d'),N=float(b.ESALS.iloc[0]),left_mm=lr[0],right_mm=lr[1],y_mm=max(lr),n_stations=len(b),split=split,station_std_max_mm=float((b[vv]*25.4).std().max())))
   station_rows.append(b.assign(section=s,split=split))
  l=layers[layers.SECTION_ID==s].sort_values('LAYER_NUM',ascending=False)
  stack=[];z=0.
  for row in l.itertuples():
   h=float(row.LAYER_THICKNESS_MM)/1000
   typ='hma' if row.BASIC_MATERIAL=='Asphalt' else 'aggregate' if row.BASIC_MATERIAL=='Aggregate' else 'subgrade'
   stack.append(dict(source_layer=int(row.LAYER_NUM),layer_id=int(row.LAYER_ID),material_id=int(row.MATERIAL_ID),type=typ,thickness_m=h,top_m=z,description=row.DESCRIPTION))
   if typ!='subgrade':z+=h
  dd=dyn[(dyn.SECTION_ID==s)&(dyn.FREQUENCY_HZ==10)&(dyn.DYNAMIC_MODULUS_GPA>0)]
  em=dd.groupby('TEMP_C').DYNAMIC_MODULUS_GPA.median().sort_index()
  rr=repeated[repeated.SECTION_ID==s].dropna(subset=['INTERCEPT_A','SLOPE_B','RESILIENT_STRAIN_200_PERCENT'])
  rr=rr[(rr.INTERCEPT_A>0)&(rr.RESILIENT_STRAIN_200_PERCENT>0)]
  X=np.c_[np.ones(len(rr)),(rr.TEMP_F-100)*5/9,np.log(rr.VERTICAL_STRESS_PSI/30)]
  # Unknown absolute INTERCEPT_A units cancel from its temperature slope.
  y=np.log(rr.INTERCEPT_A*1000**rr.SLOPE_B/rr.RESILIENT_STRAIN_200_PERCENT)
  coef=np.linalg.lstsq(X,y,rcond=None)[0]
  unbound={}
  for typ,pat in [('aggregate','Base|Class'),('subgrade','Subgrade')]:
   ar=agg[(agg.SECTION_ID==s)&agg.MATERIAL_GROUP.str.contains(pat,case=False)&(agg.RESILIENT_MODULUS>0)]
   unbound[typ]=dict(E_pa=float(ar.RESILIENT_MODULUS.median()*6894.757293168) if len(ar) else (200e6 if typ=='aggregate' else 80e6),n_lab_rows=len(ar),status='direct mixture-group lab median; not in-situ inverse' if len(ar) else 'assumed; no direct linked group')
  config=dict(section=s,cell=int(sec.loc[s].CELL),width_m=float(sec.loc[s].WIDTH_FT*.3048),censor_date=str(stop.date()),censor_reason=ee.iloc[0].EVENT_DESCRIPTION,panel=panel,layers=stack,E_temperatures_c=em.index.tolist(),E_hma_pa=(em.values*1e9).tolist(),unbound=unbound,b=float(rr.SLOPE_B.median()),gamma_raw_per_c=float(coef[1]),gamma_per_c=float(max(0,coef[1])),lab_stress_nuisance=float(coef[2]),lab_log_ratio_fit_rmse=float(np.sqrt(np.mean((X@coef-y)**2))),lab_rows=len(rr),lab_sample_ids=rr.MNROAD_ID.unique().tolist(),lab_mapping_comments=rr.COMMENTS.unique().tolist(),gamma_clipped=bool(coef[1]<0),lab_repeat_temp_support_c=[float((rr.TEMP_F.min()-32)*5/9),float((rr.TEMP_F.max()-32)*5/9)])
  configs.append(config)
  ledger.append(dict(section=s,selected_stations=str(panel),censor_date=str(stop.date()),censor_reason=config['censor_reason'],linked_lab_rows=len(rr),gamma_clipped=config['gamma_clipped'],base_assumed=unbound['aggregate']['n_lab_rows']==0))
  e.to_csv(out/f'{s}_events.csv',index=False)
 pd.DataFrame(ledger).to_csv(out/'selection.csv',index=False)
 a=pd.DataFrame(surveys).sort_values(['section','date'])
 a[a.split=='calibration'].to_csv(out/'calibration_surveys.csv',index=False)
 a[a.split=='evaluation'][['section','date','N','n_stations']].to_csv(out/'evaluation_schedule.csv',index=False)
 a[a.split=='evaluation'].to_csv(out/'evaluation_depths_RESERVED.csv',index=False)
 pd.concat(station_rows).to_csv(out/'station_observations.csv',index=False)
 write('inputs/materials.json',configs)
 t=read('TRAFFIC_MV');t['date']=pd.to_datetime(t.DAY,format=FMT)
 t=t[(t.ROADWAY_NAME=='MnROAD Mainline - Interstate 94')&(t.LANE=='Driving')&(t.date<='1999-05-01')].copy()
 if t.date.duplicated().any():raise ValueError('duplicate daily traffic')
 t.sort_values('date').to_csv(out/'daily_traffic.csv',index=False)
 w=weather();print('weather',w.groupby('LOCATION').agg(n=('date','size'),start=('date','min'),end=('date','max')).to_string())
 print(pd.DataFrame(ledger).to_string(index=False));print(a.groupby(['section','split']).size().to_string())

if __name__=='__main__':main()
