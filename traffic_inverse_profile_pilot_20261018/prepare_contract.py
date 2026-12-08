"""Read-only-source contract preparation. No mechanics imports or elevation reads."""
from pathlib import Path
import argparse, hashlib, json, platform, time, resource
import pandas as pd
import numpy as np
O=Path(__file__).resolve().parent
R=O.parent
B=R/'fem_validation_29_AA01_CN2_201804_202212'
manifest={}
audit=[]
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
 return h.hexdigest()
def freeze(p):
 p=p.resolve(); k=str(p.relative_to(R)); manifest[k]={'sha256':digest(p),'bytes':p.stat().st_size};return k
def read(rel):
 p=B/rel;k=freeze(p);d=pd.read_csv(p);audit.append({'source':k,'rows':len(d),'mode':'metadata_or_aggregate_only'});return d,k
def save(name,obj):
 (O/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def tagged(d,k,kind='derived',status='unresolved',transform='contract-v1'):
 d=d.copy();d['source_path']=k;d['source_sha256']=manifest[k]['sha256'];d['status']=status;d['provenance_kind']=kind;d['transformation_id']=transform;return d
def window(d):
 return d[(d.STATE_CODE==29)&(d.SHRP_ID=='AA00')&(d.LANE_TRF==1)&(d.DIR_TRF==7)&((d.YEAR*100+d.MONTH).between(201804,202212))].copy()
def unique(d,keys):
 d=d.drop_duplicates();assert not d.duplicated(keys).any(),f'Conflicting primary keys: {keys}';return d

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--read-only-sources',action='store_true',required=True);ap.parse_args();start=time.monotonic()
 freeze(R/'reports/FEM_TRAFFIC_INVERSE_PROFILE_PLAN_20261018.md');freeze(Path(__file__))
 s,sk=read('extracts/NALS_MONTHLY_MO_TX/NALS_MONTHLY_DISTRIB.csv')
 e,ek=read('extracts/NALS_MONTHLY_MO_TX/NALS_MONTHLY_EVAL.csv'); eval_raw=len(e)
 mk=['STATE_CODE','SHRP_ID','YEAR','MONTH','LANE_TRF','DIR_TRF'];gk=mk+['VEHICLE_CLASS','AXLE_GROUP'];bk=gk+['WEIGHT_BIN_LOW']
 e=unique(e,mk);eval_unique=len(e);s=unique(window(s),bk);e=window(e)
 c,ck=read('extracts/NALS_AXLE_VEHICLE_COUNTS/VEHICLE_CLASS_TOTAL_AXLES.csv');c=unique(window(c),gk)
 a,ak=read('extracts/NALS_AXLE_VEHICLE_COUNTS/VEHICLE_CLASS_AVG_AX_MONTH.csv');a=unique(window(a),gk)
 v,vk=read('extracts/NALS_AXLE_VEHICLE_COUNTS/VEHICLE_CLASS_ADT_MONTH.csv');v=unique(window(v),mk+['VEHICLE_CLASS'])
 codes,cok=read('schemas/CODES.csv');dictionary,dk=read('FIELD_DICTIONARY.csv')
 dec=codes[codes.CODETYPE=='AXLE_GROUP'].set_index('CODE').DETAIL.to_dict()
 s=s.merge(e,on=mk,how='left',validate='many_to_one').merge(c,on=gk,how='left',validate='many_to_one').merge(a,on=gk,how='left',validate='many_to_one').merge(v,on=mk+['VEHICLE_CLASS'],how='left',validate='many_to_one')
 s['fraction']=s.PERCENT_AXLES/100
 assert s.fraction.between(0,1).all();assert (s.WEIGHT_BIN_HIGH>=s.WEIGHT_BIN_LOW).all()
 sums=s.groupby(gk).fraction.sum().rename('fraction_sum').reset_index();s=s.merge(sums,on=gk,validate='many_to_one')
 s['unknown_mass']=(1-s.fraction_sum).clip(lower=0);s['excess_mass']=(s.fraction_sum-1).clip(lower=0)
 s['group_type']=s.AXLE_GROUP.astype(str).map(dec);assert s.group_type.notna().all()
 s['group_multiplicity']=s.AXLE_GROUP.map({1:1,2:2,3:3}) # code 4 includes 5+, so no exact multiplicity
 for col in ['bin_low_N','bin_high_N','qualified_group_count','qualified_bin_count','monitored_days']:s[col]=np.nan
 s['native_load_unit']=None;s['count_basis']='TOTAL_AXLES_MM: native axle/group semantics unresolved'
 s['native_total_count']=s.TOTAL_AXLES_MM;s['native_count_times_fraction']=s.TOTAL_AXLES_MM*s.fraction
 s['count_conversion_qualified']=False;s['count_source_path']=ck;s['count_source_sha256']=manifest[ck]['sha256']
 s['evaluation_source_path']=ek;s['evaluation_source_sha256']=manifest[ek]['sha256']
 s['qc_lane']=np.where(s.RECORD_STATUS.eq('E')&s.NALS_EVAL.isna(),'source_E_candidate','reconstruction_required')
 s['disposition']='reject_for_qualified_forcing';s['reconstruction_id']=None
 s['blockers']='NALS load units; count semantics/coverage; missing/excess probability mass where nonzero'
 s=tagged(s,sk);s['native_primary_key']=s[bk].astype(str).agg('|'.join,axis=1)
 s.to_parquet(O/'traffic_bins.parquet',index=False)
 # Reconcile source totals against independent monthly class counts without combining streams.
 counts,ctk=read('extracts/NALS_AXLE_VEHICLE_COUNTS/VEHICLE_CLASS_TOTAL_COUNT.csv');counts=unique(window(counts),mk)
 long=counts.melt(id_vars=mk,value_vars=[f'TOT_CT_SUM_{i:02}' for i in range(4,14)],var_name='class_column',value_name='native_class_count');long['VEHICLE_CLASS']=long.class_column.str[-2:].astype(int)
 rec=c.merge(a,on=gk,validate='one_to_one',how='outer').merge(long,on=mk+['VEHICLE_CLASS'],validate='many_to_one',how='left')
 rec['count_from_class_times_average']=rec.native_class_count*rec.AVERAGE_AXLES;rec['native_difference']=rec.TOTAL_AXLES_MM-rec.count_from_class_times_average
 tagged(rec,ck,transform='reconciliation-no-conversion').to_csv(O/'COUNT_RECONCILIATION.csv',index=False)
 mm,mmk=read('extracts/MONTHLY_COUNT/MM_CT.csv');mm=window(mm);types=codes[codes.CODETYPE=='TRF_DATA_TYPE'].set_index('CODE').DETAIL.to_dict();mm['data_type_decoded']=mm.TRF_DATA_TYPE.astype(str).map(types);mm['combination_rule']='keep streams separate; no addition across types'
 tagged(mm,mmk,status='audit_only').to_csv(O/'monthly_count_streams.csv',index=False)
 annual,ank=read('PROJECT_ANNUAL_TRAFFIC_WINDOW.csv');tagged(annual,ank,'source_estimated','audit_only').to_csv(O/'annual_coverage.csv',index=False)
 h,hk=read('extracts/TRF_MEPDG_NOT_AXLES/TRF_MEPDG_HOURLY_DIST.csv');h=unique(h,['STATE_CODE','SHRP_ID','YEAR','HOUR']);assert h.groupby('YEAR').PCT_HOURLY.sum().sub(100).abs().max()<1e-8;assert h.groupby('YEAR').HOUR.nunique().eq(24).all()
 h['expected_hour_fraction']=h.PCT_HOURLY/100;h['lane_applicability']='project only; lane/direction not present';h['allocation_assumption']='load independent of hour; no timestamps';tagged(h,hk,'source_estimated','conditional').to_csv(O/'hourly_allocation.csv',index=False)
 cov=s.groupby(['YEAR','MONTH','RECORD_STATUS'],dropna=False).agg(spectrum_rows=('fraction','size'),class_groups=('fraction_sum',lambda x:0)).reset_index().drop(columns='class_groups')
 gr=s[gk+['fraction_sum','unknown_mass','excess_mass']].drop_duplicates();tagged(gr,sk).to_csv(O/'spectrum_mass_audit.csv',index=False)
 cov=cov.merge(gr.groupby(['YEAR','MONTH']).agg(class_groups=('fraction_sum','size'),deficit_groups=('unknown_mass',lambda x:int((x>1e-10).sum())),excess_groups=('excess_mass',lambda x:int((x>1e-10).sum()))).reset_index(),on=['YEAR','MONTH'])
 cov['hourly_year_available']=cov.YEAR.isin(h.YEAR);cov['partial_month_rule']='unresolved daily coverage; no prorating applied';cov['start_boundary']=np.where((cov.YEAR==2018)&(cov.MONTH==4),'2018-04-23; time known from metadata, traffic timezone unresolved','calendar month');cov['end_boundary']=np.where((cov.YEAR==2022)&(cov.MONTH==12),'2022-12-07; time known from metadata, traffic timezone unresolved','calendar month')
 tagged(cov,sk,status='not_forcing_ready').to_csv(O/'coverage.csv',index=False)
 q,qk=read('LASER_SURVEY_QUALIFICATION.csv');vispath=R/'outputs/laser_section_selection_20261013/29_AA01_laser_visits.csv';visk=freeze(vispath);vis=pd.read_csv(vispath)
 # Exclude saved rut outcomes from registry: chronology/support only.
 q=q[['visit','run','date','native_stations','native_points','station_min_m','station_max_m','profile_span_median_m','metadata_width_m']]
 q=q.merge(vis[['VISIT_NO','RUN_NUMBER','START_TIME','PVMT_WIDTH','DEVICE_CODE','CONSTRUCTION_NO','AVG_SURFACE_TEMP']],left_on=['visit','run'],right_on=['VISIT_NO','RUN_NUMBER'],validate='one_to_one')
 q['role']=['initial_reference','calibration_1','calibration_2','sealed_retrospective_evaluation'];q['registration_status']='unresolved physical lateral/station origin and datum';q['metadata_width_difference_m']=q.PVMT_WIDTH-q.metadata_width_m;q['temperature_status']=np.where(q.AVG_SURFACE_TEMP.eq(0),'zero not qualified','metadata only')
 tagged(q,qk,status='metadata_only').to_csv(O/'survey_registry.csv',index=False)
 save('OBSERVATION_CONTRACT.json',{'roles':dict(zip(q.date,q.role)),'calibration_station_indices_zero_based':[round(j*498/11) for j in range(12)],'station_identity_rule':'indices only; native IDs must be resolved before extraction','registration':'unresolved; no measured physical evolution claim','normalization':'reference-line operator unresolved; remove only documented datum modes','signed_elevation':'upward positive mm; z_pred=z_2018-1000*u_down_m','wire':'max(mean(LLH over 499),mean(RLH over 499)); operator/edges unqualified','support':'registered intersection; future edges cannot initialize baseline','later_visits':'2023/2024 metadata only, optional extension','elevation_reads':0,'full_visit_wire_claim_allowed':False})
 assumptions={'load_units':'unavailable; no conversion from magnitude or neighboring table','group_counts':'native totals retained; no axle/group multiplication until semantics qualified','missing_mass':'no renormalization; support upper bound unavailable','C_2H':'reconstruction required; no zero loading or automatic adjacent-month fill','hourly':'annual project pattern only; load/hour independence assumed if used','timing':'no aggregate timestamp generation; partial months unresolved','raw_SQL':'Boolean-corrupted identities quarantined; no restore','registration':'unresolved documentary evidence','reconstruction_rule':'not frozen; no reconstructed forcing generated'}
 save('ASSUMPTIONS.json',assumptions)
 save('TRAFFIC_QUALIFICATION.json',{'source_eval_rows':eval_raw,'unique_eval_rows':eval_unique,'exact_duplicates_removed':eval_raw-eval_unique,'months':len(cov),'status_months':cov.RECORD_STATUS.value_counts().to_dict(),'rows':len(s),'class_group_months':len(gr),'mass_sum_min_percent':float(gr.fraction_sum.min()*100),'mass_sum_max_percent':float(gr.fraction_sum.max()*100),'groups_over_0_1_percentage_point':int(((gr.fraction_sum-1).abs()>0.001+1e-12).sum()),'qualified_forcing_rows':0,'dispositions':s.disposition.value_counts().to_dict(),'blockers':assumptions,'source_dependencies':list(manifest)})
 (O/'IVR_AVAILABILITY_REQUEST.md').write_text('''# Unsent IVR availability specification

Missouri 29-AA00 serving 29-AA01 CN2, westbound lane 1, 2016–2024; prioritize 2018–2022.

Request native individual WIM vehicle records, layouts/version, timestamp resolution, time zone/DST, lane mapping, station relocations, monitoring-to-section mapping, classification rules, axle weights/spacings, speeds, validity codes, WIM calibration/error logs and day/hour coverage. Request release-specific NALS load-bin units, overflow/support metadata and whether TOTAL_AXLES_MM counts individual axles or groups. Request laser lateral/station origins, registration/control, reference-line and wire processing, device/calibration changes, baseline edge coverage, and the station location of the 2016 repair.

Validate uniqueness, axle/group consistency, chronological ordering and clock resets, dropped periods, duplicates, plausible spacing/speed, and gross/axle weight consistency using documented resolution. Keep rejected counts. Static WIM weights do not measure dynamic tire force or pressure. Missing periods require labeled reconstruction.

This specification has not been sent; no recipient address is assumed.
''')
 save('INPUT_READ_AUDIT.json',audit);save('PRESERVATION_BEFORE.json',manifest)
 changed=[k for k,vv in manifest.items() if digest(R/k)!=vv['sha256']];assert not changed
 save('PRESERVATION_AFTER.json',{'checked_sources':len(manifest),'changed_sources':changed})
 save('ENVIRONMENT.json',{'python':platform.python_version(),'pandas':pd.__version__,'platform':platform.platform()})
 save('DECISION.json',{'contract_complete':True,'qualified_traffic_forcing':False,'physical_profile_evolution_qualified':False,'FEM_started':False,'inverse_started':False,'next_action':'resolve load units, count basis/coverage and profile registration before selecting reference pass'})
 save('COMPUTE_LEDGER.json',{'wall_seconds':time.monotonic()-start,'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'FEM_solves':0,'objective_evaluations':0})
 (O/'REPORT.md').write_text(f'''# Traffic and observation contract — 18 October 2026

Implemented the plan's first executable task only. Source files were read without importing FEM modules. No native elevations or held-out profiles were read, and no simulation, fitting, or external request occurred.

## Findings

- {len(s):,} spectrum rows, {len(cov)} months; {cov.RECORD_STATUS.value_counts().to_dict()}.
- Evaluation rows: {eval_raw} raw, {eval_unique} exact unique. Duplicate evaluation records were removed before validated joins.
- {len(gr):,} class/group/month distributions; sums range {gr.fraction_sum.min()*100:.2f}–{gr.fraction_sum.max()*100:.2f}%. Both missing and excess mass remain explicit, without normalization.
- Group codes decode from the saved source code table. Code 4 includes 5+ groups, so its multiplicity remains null.
- NALS bin units remain undocumented in the saved field dictionary. SI endpoints and qualified group/bin counts remain null. Native totals, fractions and their arithmetic products are retained for auditing only.
- Monthly totals/averages/class counts are joined in COUNT_RECONCILIATION.csv. Agreement does not itself resolve individual-axle versus group semantics or monitored versus expanded count basis.
- Annual coverage and separate monthly count streams are retained. Annual hourly patterns sum to 100%; applicability to the specific lane and independence from load remain conditional. No passage timestamps or daily expansion were fabricated.
- Four survey roles and twelve station indices are frozen in OBSERVATION_CONTRACT.json. Physical registration, datum, baseline edge coverage and official wire operator remain unresolved. Metadata width differences and the zero surface-temperature entry remain explicit.

## Decision

The contract is reviewable, but qualified historical forcing and measured physical profile evolution are blocked. Every spectrum row is retained and rejected for qualified forcing pending the listed evidence; E is only a source QC candidate, not full acceptance. C/2H periods require a separately frozen reconstruction rule. No adjacent-month substitution or bounded heavy-tail claim is justified yet.

Inspect TRAFFIC_QUALIFICATION.json, spectrum_mass_audit.csv, COUNT_RECONCILIATION.csv, coverage.csv and survey_registry.csv. IVR_AVAILABILITY_REQUEST.md is unsent. Resolve load units, count semantics/coverage and registration before selecting the numerical reference pass.

## Reproduction and preservation

Run `python3 traffic_inverse_profile_pilot_20261018/prepare_contract.py --read-only-sources` from the project root. Writes are confined to this successor directory. {len(manifest)} consulted input/code hashes were verified unchanged after preparation; INPUT_READ_AUDIT.json records aggregate/metadata reads. Historical experiment directories were not edited. No historical solver coefficients were copied.
''')
 print(json.dumps({'rows':len(s),'months':len(cov),'sources_verified':len(manifest),'wall_seconds':time.monotonic()-start}))
if __name__=='__main__': main()
