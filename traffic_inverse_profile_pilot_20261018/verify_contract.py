"""Contract boundary and source-preservation checks, including duplicate-key fixture."""
from pathlib import Path
import json
import pandas as pd
from prepare_contract import unique,digest
O=Path(__file__).resolve().parent;R=O.parent
s=pd.read_parquet(O/'traffic_bins.parquet');q=pd.read_csv(O/'survey_registry.csv');h=pd.read_csv(O/'hourly_allocation.csv')
checks={}
checks['native_rows_keys']=len(s)==57200 and s.native_primary_key.is_unique
checks['no_invented_SI_counts']=s[['bin_low_N','bin_high_N','qualified_group_count','qualified_bin_count']].isna().all().all()
checks['mass_not_renormalized']=(s.fraction-s.PERCENT_AXLES/100).abs().max()==0 and s.unknown_mass.max()>.15
checks['all_dispositions_explicit']=s.disposition.notna().all() and not s.count_conversion_qualified.any()
checks['QC_not_promoted']=set(s[s.RECORD_STATUS.eq('C')].qc_lane)=={'reconstruction_required'}
checks['roles_chronological']=q.role.tolist()==['initial_reference','calibration_1','calibration_2','sealed_retrospective_evaluation']
checks['no_rut_outcomes_in_registry']=not any('wire' in c or 'rut' in c for c in q.columns)
checks['hourly_conservation']=h.groupby('YEAR').expected_hour_fraction.sum().sub(1).abs().max()<1e-12
checks['no_aggregate_timestamps']=not any('timestamp' in c.lower() for c in s.columns)
x=pd.DataFrame({'key':[1,1],'value':[2,2]});checks['exact_duplicate_fixture']=len(unique(x,['key']))==1
try:
 unique(pd.DataFrame({'key':[1,1],'value':[2,3]}),['key']);checks['conflicting_duplicate_fixture']=False
except AssertionError:checks['conflicting_duplicate_fixture']=True
manifest=json.loads((O/'PRESERVATION_BEFORE.json').read_text());checks['sources_unchanged']=all(digest(R/k)==v['sha256'] for k,v in manifest.items())
checks={k:bool(v) for k,v in checks.items()};(O/'VERIFICATION.json').write_text(json.dumps(checks,indent=2)+'\n');assert all(checks.values()),checks
print(json.dumps(checks,indent=2))
