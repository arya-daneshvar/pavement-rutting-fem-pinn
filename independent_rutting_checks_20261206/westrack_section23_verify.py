"""Reproduce the Section 23 check from published Tables 135 and 142; no imputation."""
from pathlib import Path
import csv, math, statistics as stats
P=Path(__file__).resolve().parent
with (P/'westrack_section23_interface.csv').open() as f:
    p=list(csv.DictReader(f))
with (P/'westrack_section23_join.csv').open() as f:
    j=list(csv.DictReader(f))
x=[float(r['offset_m']) for r in p]
assert len(x)==len(set(x))==37
assert sum(r['exact_date_match']=='true' for r in j)==4
assert {float(r['right_wheelpath_rut_mm']) for r in j if r['exact_date_match']=='true'}=={15}
def rms(first,last):
    assert first!=last
    d=[float(r[last+'_mm'])-float(r[first+'_mm']) for r in p]
    xc=[v-stats.mean(x) for v in x]
    dc=[q-stats.mean(d) for q in d]
    b=sum(v*q for v,q in zip(xc,dc))/sum(v*v for v in xc)
    return math.sqrt(stats.mean((q-b*v)**2 for v,q in zip(xc,dc)))
matched=rms('1996-10-14','1996-12-09')
full=rms('1996-08-07','1996-12-09')
assert abs(matched-1.225254)<1e-6 and abs(full-2.737318)<1e-6
print(f'Exact endpoint interface change {matched:.6f} mm; full August–December {full:.6f} mm.')
