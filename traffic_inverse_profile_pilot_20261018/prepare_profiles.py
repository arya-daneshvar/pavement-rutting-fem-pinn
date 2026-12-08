"""Prepare earlier visits only. Seal whole-source bytes without reading 2022 elevations."""
from runtime import *
import pandas as pd,numpy as np
from observations import reference_line,wire,signed_change

def main():
 src=ROOT/'fem_validation_29_AA01_CN2_201804_202212/NATIVE_LASER_POINTS.parquet';idx=ROOT/'fem_validation_29_AA01_CN2_201804_202212/extracts/PROFILES/MON_T_PROF_INDEX_POINT.csv';register([src,idx,ROOT/'outputs/laser_section_selection_20261013/RHB_IMP.json',ROOT/'outputs/laser_section_selection_20261013/MNT_IMP.json'])
 # Select permitted rows at read time; future index rows not retained or consulted.
 import csv
 with idx.open() as f:early_index=[r for r in csv.DictReader(f) if r['VISIT_NO'] in ['29AA01SD','29AA01SF','29AA01SG']]
 index=pd.DataFrame(early_index);index.STATION=index.STATION.astype(float);rows=[];supports=[];stations=None
 rolemap={'29AA01SD':'initial_reference','29AA01SF':'calibration_1','29AA01SG':'calibration_2'}
 # Verify exact metadata visit identifier for 2021 instead of guessing.
 registry=pd.read_csv(O/'survey_registry.csv');rolemap=dict(zip(registry[registry.role!='sealed_retrospective_evaluation'].visit,registry[registry.role!='sealed_retrospective_evaluation'].role))
 with idx.open() as f:early_index=[r for r in csv.DictReader(f) if r['VISIT_NO'] in rolemap]
 index=pd.DataFrame(early_index);index.STATION=index.STATION.astype(float)
 for visit,role in rolemap.items():
  d=pd.read_parquet(src,filters=[('VISIT_NO','==',visit)],columns=['VISIT_NO','RUN_NUMBER','STATION','TRANS_OFFSET','NORMALIZED_ELEVATION','RECORD_STATUS']);assert len(d)>0
  assert not d.duplicated(['VISIT_NO','RUN_NUMBER','STATION','TRANS_OFFSET']).any()
  native_stations=sorted(d.STATION.unique());assert len(native_stations)==499
  if stations is None:stations=native_stations
  assert np.allclose(stations,native_stations,atol=1e-4)
  d['registered_x_m']=np.nan;d['registered_y_m']=np.nan;d['native_offset_m']=d.TRANS_OFFSET;d['signed_elevation_mm']=d.NORMALIZED_ELEVATION;d['role']=role;d['section']='29-AA01';d['CN']=2;d['registration_transform_id']='unresolved_repeat_control';d['provenance_kind']='measured';d['status']='native_coordinates_only';d['source_path']=str(src.relative_to(ROOT));d['source_sha256']=sha(src);d['transformation_id']='retain-native-shoulder-offset-v1';d['native_primary_key']=d[['VISIT_NO','RUN_NUMBER','STATION','TRANS_OFFSET']].astype(str).agg('|'.join,axis=1)
  d.to_parquet(O/f'profiles_{role}.parquet',index=False)
  ii=index[index.VISIT_NO==visit].drop_duplicates();assert not ii.duplicated(['VISIT_NO','RUN_NUMBER','STATION']).any()
  for station,g in d.groupby('STATION'):
   g=g.sort_values('TRANS_OFFSET');x=g.TRANS_OFFSET.to_numpy();z=g.NORMALIZED_ELEVATION.to_numpy();w=wire(x,z);match=ii[np.isclose(ii.STATION,station,atol=1e-4)];assert len(match)==1;official=match[['LLH_DEPTH_WIRE_REF','RLH_DEPTH_WIRE_REF']].iloc[0].astype(float).to_numpy();rows.append(dict(visit=visit,role=role,station_m=station,LLH_recomputed_mm=w[0],RLH_recomputed_mm=w[1],LLH_official_mm=official[0],RLH_official_mm=official[1],LLH_difference_mm=w[0]-official[0],RLH_difference_mm=w[1]-official[1],orientation='native shoulder-offset halves; physical LLH mapping unresolved'));supports.append(dict(visit=visit,station_m=station,native_offset_min=x[0],native_offset_max=x[-1],points=len(x),endpoint_normalized_max_mm=max(abs(z[0]),abs(z[-1]))))
 pd.DataFrame(rows).to_csv(O/'WIRE_ROUNDTRIP_EARLY.csv',index=False);pd.DataFrame(supports).to_csv(O/'EARLY_NATIVE_SUPPORT.csv',index=False)
 # Synthetic signed operator tests: remove affine datum, retain uplift/depression; never fit future contacts.
 x=np.linspace(0,3,101);z0=np.sin(x)*2;dz=-2*np.exp(-((x-.8)/.15)**2)+np.exp(-((x-1.5)/.2)**2);test=signed_change(x,z0,z0+dz);expected=reference_line(x,dz)
 tests={'signed_linearity':float(abs(test-expected).max())<1e-12,'uplift_preserved':bool(test.max()>.9),'settlement_preserved':bool(test.min()<-1.9),'affine_invariance':bool(abs(reference_line(x,z0+2+3*x)-reference_line(x,z0)).max()<1e-12),'wire_affine_invariance':bool(abs(wire(x,z0+2+3*x)-wire(x,z0)).max()<1e-12)}
 save('OBSERVATION_TESTS.json',{'checks':tests,'pass':all(tests.values())})
 save('HELDOUT_SEAL.json',{'source_path':str(src.relative_to(ROOT)),'sha256':sha(src),'heldout_visit':'29AA01SH','status':'metadata-only; no heldout elevation read; no prediction seal exists yet','read_filters':list(rolemap),'registered_coordinate_status':'unresolved','evaluation_allowed':False})
 save('PROFILE_PREPARATION.json',{'earlier_profiles':3*499,'earlier_points':len(pd.DataFrame(supports)) and int(pd.DataFrame(supports).points.sum()),'calibration_station_indices_zero_based':[round(j*498/11) for j in range(12)],'calibration_station_ids_m':[stations[round(j*498/11)] for j in range(12)],'registration_qualified':False,'physical_evolution_fit_allowed':False,'wire_roundtrip_max_abs_mm':float(pd.DataFrame(rows)[['LLH_difference_mm','RLH_difference_mm']].abs().max().max()),'wire_note':'independent early roundtrip mismatch; no official-wire prediction claim','heldout_elevation_reads':0})
 record('profiles','prepared_native_only',heldout_elevation_reads=0)
 print(json.loads((O/'PROFILE_PREPARATION.json').read_text()))
if __name__=='__main__':main()
