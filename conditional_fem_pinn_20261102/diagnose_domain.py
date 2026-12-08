"""Separate domain/vertical-grid diagnosis, preserving teacher run 001."""
from pathlib import Path
import pandas as pd,numpy as np,json,time
from fem_fixed_grid import solve
H=Path(__file__).resolve().parent
def main():
 out=H/'domain_diagnosis_001';out.mkdir(exist_ok=False)
 d=pd.read_csv(H/'cohort_002/ELIGIBLE_ROWS.csv');r=d[d.section_id.eq('12_1030_CN1')].iloc[0]
 kw=dict(h=r.ac_thickness_mm/1000,b=r.base_thickness_mm/1000,E=(r.E_ac_ref_MPa,r.E_base_MPa,r.E_subgrade_MPa));rows=[]
 for width,depth in [(14.4,8.),(21.6,12.),(28.8,16.),(43.2,24.)]:
  s=solve(**kw,nx_lane=144,nz_layer=12,width=width,depth=depth)
  rec=dict(width=width,depth=depth,LLH_mm=s['scalar'][0],RLH_mm=s['scalar'][1],Y_mm=s['scalar'][2],residual=s['residual'])
  rows.append(rec);pd.DataFrame(rows).to_csv(out/'SCALARS.csv',index=False);print(rec,flush=True)
if __name__=='__main__':main()
