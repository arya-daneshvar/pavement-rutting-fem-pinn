"""Recover dated material records without inheriting undated analysis summaries."""
from pathlib import Path
from io import StringIO
import subprocess,json,hashlib
import pandas as pd
H=Path(__file__).resolve().parent;R=H.parent
def main():
    out=H/'temporal_audit_001';out.mkdir(exist_ok=False)
    db=R/'01 - LTPP/SDR/SDR39 - MATERIAL_TEST/Material_Test.accdb'
    d=pd.read_csv(R/'brute_force_rutting_20261017/dataset.csv')
    frames={};tables=['TST_AC01','TST_AC02','TST_AC03','TST_AC04','TST_SAMPLE_BASIC_INFO','TST_ESTAR_MASTER']
    for table in tables:
        raw=subprocess.run(['mdb-export',str(db),table],capture_output=True,text=True,check=True).stdout
        f=pd.read_csv(StringIO(raw),dtype=str);f['physical_id']=pd.to_numeric(f.STATE_CODE).astype(int).astype(str).str.zfill(2)+'_'+f.SHRP_ID.str.zfill(4)
        f=f[f.physical_id.isin(set(d.physical_id))].copy();f.to_csv(out/(table+'.csv'),index=False);frames[table]=f
    rows=[]
    for table in ['TST_AC01','TST_AC02','TST_AC03','TST_AC04']:
        f=frames[table];f['section_id']=f.physical_id+'_CN'+pd.to_numeric(f.CONSTRUCTION_NO).astype(int).astype(str)
        f['test_date']=pd.to_datetime(f.TEST_DATE,errors='coerce',format='mixed')
        by={k:g for k,g in f.groupby('section_id')}
        for _,r in d.iterrows():
            g=by.get(r.section_id,f.iloc[:0]);o=pd.Timestamp(r.origin_date)
            rows.append(dict(row_id=r.row_id,section_id=r.section_id,table=table,source_records=len(g),missing_test_date=int(g.test_date.isna().sum()),pre_origin_test_records=int(g.test_date.lt(o).sum()),post_origin_test_records=int(g.test_date.ge(o).sum()),pre_origin_1yr_lag_records=int(g.test_date.lt(o-pd.DateOffset(years=1)).sum())))
    q=pd.DataFrame(rows);q.to_csv(out/'ROW_TEMPORAL_COVERAGE.csv',index=False)
    summary=q.groupby('table').agg(forecast_rows=('row_id','size'),rows_with_pre_origin_test=('pre_origin_test_records',lambda x:int(x.gt(0).sum())),rows_with_post_origin_test=('post_origin_test_records',lambda x:int(x.gt(0).sum())),rows_with_pre_origin_1yr_lag=('pre_origin_1yr_lag_records',lambda x:int(x.gt(0).sum())))
    summary.to_csv(out/'SUMMARY.csv')
    result=dict(database_sha256=hashlib.sha256(db.read_bytes()).hexdigest(),interpretation='Raw dated tests exist. Undated analysis summaries cannot be assumed to use only pre-origin tests. Test dates do not prove record release dates; a lag is an explicit availability assumption.',status='input audit only; no models fitted or outcome-based selections')
    (out/'PROVENANCE.json').write_text(json.dumps(result,indent=2));print(summary.to_string())
if __name__=='__main__':main()
