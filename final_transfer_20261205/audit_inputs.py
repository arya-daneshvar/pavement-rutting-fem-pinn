from mnroad import H,R,F,DEFAULT_DATA,X,remove_datum
from data import scans
import pandas as pd,numpy as np,json
def main():
    summary,raw=scans(DEFAULT_DATA)
    old=pd.read_csv(F/'full_timeline_profiles.csv').query("model=='Persistence'")
    errors=[]
    for (day,s),g in old.groupby(['day','station']):
        z=remove_datum(raw[(pd.Timestamp(day),'Inside',s,1)])
        errors.append(np.max(abs(z-g.sort_values('x_m').actual_mm)))
    assert max(errors)<1e-7
    path=R/'02 - First test/data/interim'
    d=pd.read_csv(H/'origin/cold_start/inputs.csv')
    a=pd.read_csv(path/'traffic_annual.csv',dtype={'SHRP_ID':str})
    c=pd.read_csv(path/'climate_annual.csv',dtype={'SHRP_ID':str})
    for f in (a,c):
        f['site']=f.STATE_CODE.astype(str).str.zfill(2)+'_'+f.SHRP_ID.str.zfill(4)
    for row in d.itertuples():
        year=pd.Timestamp(row.origin_date).year
        traffic=a.loc[(a.site==row.physical_id)&a.YEAR.between(year-5,year-1),'KESAL_YEAR']
        assert np.isclose(traffic.median(),row.historical_annual_kesal)
        weather=c.loc[(c.site==row.physical_id)&c.YEAR.between(year-10,year-1)]
        for col in ['MEAN_ANN_TEMP_AVG','DAYS_ABOVE_32_C_YR','DAYS_BELOW_0_C_YR']:
            assert np.isclose(weather[col].mean(),getattr(row,'historical_'+col),equal_nan=True)
        assert row.traffic_start[:10]<row.origin_date[:10]
    (H/'input_audit.json').write_text(json.dumps(dict(raw_inside_profiles=len(errors),max_alignment_error_mm=float(max(errors)),origin_history_rows=len(d)),indent=2))
if __name__=='__main__':main()
