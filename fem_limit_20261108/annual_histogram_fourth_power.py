"""Dictionary-backed audit of project annual single-axle histograms.

This does not repair NALS units or certify histogram annualization/section-lane
mapping. Fourth-power quantities below are conditional histogram comparators.
"""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
P=Path(__file__).resolve().parent;A=P.parent/'fem_validation_29_AA01_CN2_201804_202212'
OUT=P/'annual_single_axle_fourth_power_001'
def main():
 OUT.mkdir(exist_ok=False)
 sources=dict(histogram=A/'extracts/TRAFFIC/TRF_MONITOR_AXLE_DISTRIB.csv',counts=A/'extracts/TRAFFIC/TRF_MONITOR_LTPP_LN.csv',dictionary=A/'FIELD_DICTIONARY.csv',codes=P.parent/'01 - LTPP/SDR/SDR39 - BACKCALCULATION/export_csv/CODES.csv')
 protocol=dict(scope='project29-AA00 annual recorded histogram; single-axle comparator only; not certified field forcing for29-AA01',reference_kN=80.,bin_interval_assumption='Regular bins1..39 have width WEIGHT_BIN_SIZE around documented(i-.5)*size midpoint; bin40 is the documented open tail greater than39*size',count_scope='Recorded histogram frequency; annualization/reconciliation with counted versus estimated totals is audited, not silently repaired',NALS_units_resolved=False,section_lane_mapping_certified=False,measured_profiles_used=False,source_sha256={k:hashlib.sha256(v.read_bytes()).hexdigest() for k,v in sources.items()})
 (OUT/'PROTOCOL_BEFORE_COMPUTATION.json').write_text(json.dumps(protocol,indent=2))
 fields=pd.read_csv(sources['dictionary']).fillna('');evidence=fields[fields.TABLENAME.eq('TRF_MONITOR_AXLE_DISTRIB')&fields.FIELDNAME.isin(['WEIGHT_BIN_SIZE','AX_CT_01','AX_CT_40','AXLE_GROUP'])]
 assert evidence.set_index('FIELDNAME').loc['WEIGHT_BIN_SIZE','UNITS'].strip()=='lb'
 assert 'greater than 39' in evidence.set_index('FIELDNAME').loc['AX_CT_40','DESCRIPTION']
 evidence.to_csv(OUT/'DICTIONARY_EVIDENCE.csv',index=False)
 codes=pd.read_csv(sources['codes']).fillna('');codes=codes[codes.CODETYPE.eq('AXLE_GROUP')];codes.to_csv(OUT/'AXLE_GROUP_CODES.csv',index=False)
 assert codes[codes.CODE.astype(str).eq('1')].DETAIL.iloc[0]=='Single axle'
 h=pd.read_csv(sources['histogram']);count=pd.read_csv(sources['counts'])
 h[h.RECORD_STATUS.ne('E')].to_csv(OUT/'EXCLUDED_STATUS_ROWS.csv',index=False)
 h=h[h.RECORD_STATUS.eq('E')&h.AXLE_GROUP.eq(1)].copy()
 assert set(h.SHRP_ID)=={'AA00'} and set(h.STATE_CODE)=={29} and h.WEIGHT_BIN_SIZE.eq(1000).all()
 columns=[f'AX_CT_{i:02d}' for i in range(1,41)];n=h[columns].to_numpy(float)
 assert np.isfinite(n).all() and (n>=0).all() and np.array_equal(n,np.round(n))
 h['histogram_count']=n.sum(axis=1)
 keys=['STATE_CODE','SHRP_ID','YEAR','VEHICLE_CLASS']
 compare=h[keys+['histogram_count']].merge(count[keys+['SINGLE_AX_COUNTED','SINGLE_AX_EST','WEIGHT_DAYS']],on=keys,how='left',validate='one_to_one')
 assert compare.SINGLE_AX_COUNTED.notna().all()
 compare['minus_counted']=compare.histogram_count-compare.SINGLE_AX_COUNTED
 compare['minus_estimated']=compare.histogram_count-compare.SINGLE_AX_EST
 compare.to_csv(OUT/'COUNT_RECONCILIATION.csv',index=False)
 lb_to_kN=.45359237*9.80665/1000
 low=np.arange(40)[None,:]*h.WEIGHT_BIN_SIZE.to_numpy()[:,None]*lb_to_kN
 high=low[:,:39]+h.WEIGHT_BIN_SIZE.to_numpy()[:,None]*lb_to_kN
 h['conditional_D4_lower']=np.sum(n*(low/80.)**4,axis=1)
 h['conditional_D4_upper_finite_bins']=np.sum(n[:,:39]*(high/80.)**4,axis=1)
 h['closed_bin_midpoint_D4']=np.sum(n[:,:39]*((low[:,:39]+high)/2/80.)**4,axis=1)
 h['overflow_count']=n[:,39].astype(int)
 rows=[]
 for year,g in h.groupby('YEAR',sort=True):
  tail=int(g.overflow_count.sum());rows.append(dict(year=int(year),project='29-AA00',single_axle_histogram_count=int(g.histogram_count.sum()),overflow_count=tail,conditional_D4_lower=float(g.conditional_D4_lower.sum()),conditional_D4_upper=None if tail else float(g.conditional_D4_upper_finite_bins.sum()),upper_unbounded=bool(tail),closed_bins_only_midpoint_D4=float(g.closed_bin_midpoint_D4.sum())))
 pd.DataFrame(rows).to_csv(OUT/'CONDITIONAL_ANNUAL_SINGLE_AXLE_D4.csv',index=False)
 h[keys+['WEIGHT_BIN_SIZE','histogram_count','overflow_count','conditional_D4_lower','conditional_D4_upper_finite_bins','closed_bin_midpoint_D4']].to_csv(OUT/'CLASS_DIAGNOSTICS.csv',index=False)
 result=dict(passed=True,scope=protocol['scope'],units_verified_for_table='TRF_MONITOR_AXLE_DISTRIB only, lb',group_code_verified='1=Single axle; other axle groups not converted to ESAL',rows=len(h),years=sorted(map(int,h.YEAR.unique())),histogram_matches_counted_rows=int(compare.minus_counted.eq(0).sum()),histogram_matches_estimated_rows=int(compare.minus_estimated.eq(0).sum()),max_absolute_difference_counted=int(abs(compare.minus_counted).max()),max_absolute_difference_estimated=int(abs(compare.minus_estimated).max()),overflow_rows=h[h.overflow_count.gt(0)][keys+['overflow_count']].to_dict('records'),annualization_certified=False,section_lane_mapping_certified=False,NALS_units_resolved=False,physical_FEM_forcing_promoted=False,interpretation='Positive overflow count makes the fourth-power upper bound unbounded without an independently documented maximum load. Closed-bin midpoint is not an estimate of the missing tail. Histograms are much closer to estimated totals than raw counted totals; retain this discrepancy.',annual=rows)
 (OUT/'VERIFICATION.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='annual'},indent=2))
if __name__=='__main__':main()
