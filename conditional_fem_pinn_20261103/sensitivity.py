"""Declared conditional input/state sensitivity; never refit using outcomes."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
from fem import wire
H=Path(__file__).resolve().parent;R=H.parent
def main():
 out=H/'sensitivity_001';out.mkdir(exist_ok=False)
 d=pd.read_csv(H/'cohort_002/ELIGIBLE_ROWS.csv')
 tr=pd.read_csv(R/'02 - First test/data/interim/traffic_annual.csv',dtype={'SHRP_ID':str})
 tr['physical_id']=tr.STATE_CODE.astype(int).astype(str).str.zfill(2)+'_'+tr.SHRP_ID.str.zfill(4)
 rows=[];traffic=[]
 for sid,g in d.groupby('section_id'):
  folder=H/'teachers_001'/sid;st=json.loads((folder/'STATUS.json').read_text())
  if not st['teacher_qualified']:continue
  t=np.load(folder/'TEACHER.npz');x=t['x'];down=t['u_m'].reshape(-1,2)[:len(x),1];unit=t['scalar_mm']
  for _,r in g.iterrows():
   N=r.assumed_N;T=r.assumed_T_F;scale=(N/1e6)**.4791*(T/100)**1.5606
   scenarios={'primary':scale,'traffic_half':scale*.5**.4791,'traffic_double':scale*2**.4791,
    'temperature_minus10C':scale*((T-18)/T)**1.5606,'temperature_plus10C':scale*((T+18)/T)**1.5606,
    'warm_plus10C_and_all_moduli_half':scale*((T+18)/T)**1.5606*2,
    'cold_minus10C_and_all_moduli_double':scale*((T-18)/T)**1.5606*.5,
    'all_moduli_half':scale*2,'all_moduli_double':scale*.5,'law_coefficient_half':scale*.5,'law_coefficient_double':scale*2,
    'contact_pressure_500kPa':scale*5/7,'contact_pressure_900kPa':scale*9/7,
    'assumed_nonzero_permanent_state_100k_equivalent_reps':((N+1e5)/1e6)**.4791*(T/100)**1.5606}
   start=pd.Timestamp(r.assumed_traffic_start);target=pd.Timestamp(r.target_date);origin=pd.Timestamp(r.origin_date)
   for shift in [-1,1]:
    shifted=start+pd.DateOffset(years=shift);years=max(0.,(target-shifted).total_seconds()/(365.25*86400));n=1000*r.historical_annual_kesal*years
    scenarios[f'assumed_reset_and_traffic_start_shift_{shift:+d}year']=(n/1e6)**.4791*(T/100)**1.5606
   # Alternative: use every available annual record strictly before origin year.
   # Missing/prediction calendar years use the same pre-origin median rate.
   known=tr[(tr.physical_id==r.physical_id)&(tr.YEAR<origin.year)].copy()
   known=known[pd.to_numeric(known.KESAL_YEAR,errors='coerce').ge(0)]
   if known.YEAR.duplicated().any():raise ValueError('Duplicate annual traffic keys')
   known=known.set_index('YEAR');n=0.;missing_exposure=0.;known_exposure=0.
   for year in range(start.year,target.year+1):
    lo=max(start,pd.Timestamp(year,1,1));hi=min(target,pd.Timestamp(year+1,1,1))
    fraction=max(0.,(hi-lo).total_seconds()/((pd.Timestamp(year+1,1,1)-pd.Timestamp(year,1,1)).total_seconds()))
    use=year in known.index;rate=float(known.loc[year,'KESAL_YEAR']) if use else r.historical_annual_kesal
    exposure=rate*1000*fraction;n+=exposure
    if use:known_exposure+=exposure
    else:missing_exposure+=exposure
    traffic.append(dict(row_id=r.row_id,year=year,fractional_year=fraction,KESAL_year=rate,record_or_reconstruction='pre-origin annual source record' if use else 'stationary median reconstruction/projection',source_status=str(known.loc[year,'RECORD_STATUS']) if use else 'assumed',source_table=str(known.loc[year,'traffic_source']) if use else 'pre-origin five-year median',equivalent_axles=exposure))
   scenarios['annual_records_plus_stationary_missing_and_future']=(n/1e6)**.4791*(T/100)**1.5606
   for name,s in scenarios.items():
    pred=unit*s
    rows.append(dict(row_id=r.row_id,section_id=sid,physical_id=r.physical_id,evaluation_role=r.evaluation_role,scenario=name,LLH_mm=pred[0],RLH_mm=pred[1],Y_mm=pred[2],delta_primary_mm=pred[2]-unit[2]*scale))
   # An assumed 1-mm initial depression, no measured profile/label used.
   assumed=.001*np.exp(-((x+.8)/.25)**2)
   pred=wire(x,down*scale+assumed)
   rows.append(dict(row_id=r.row_id,section_id=sid,physical_id=r.physical_id,evaluation_role=r.evaluation_role,scenario='assumed_initial_surface_left_depression_1mm',LLH_mm=pred[0],RLH_mm=pred[1],Y_mm=pred[2],delta_primary_mm=pred[2]-unit[2]*scale))
 pd.DataFrame(rows).to_csv(out/'PREDICTIONS.csv',index=False);pd.DataFrame(traffic).to_csv(out/'ANNUAL_TRAFFIC_LEDGER.csv',index=False)
 (out/'METHOD.json').write_text(json.dumps(dict(primary='stationary pre-origin five-year median equivalent axle backcast/projection',alternative='observed/estimated annual source records strictly before origin year; all missing and forecast years reconstructed',state='100k equivalent repetitions and a separate 1mm initial depression are assumed sensitivities, never recovered states',moduli='common proportional scaling is exact for this linear sequential model with fixed Poisson ratios',outcome_selection=False),indent=2))
if __name__=='__main__':main()
