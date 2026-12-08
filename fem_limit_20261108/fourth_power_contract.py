"""User-requested axle-load damage reference, distinct from constitutive flow."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent

def equivalent_repetitions(loads,counts,reference_load=80.,exponent=4.):
    loads=np.asarray(loads,float);counts=np.asarray(counts,float)
    if loads.shape!=counts.shape or np.any(loads<0) or np.any(counts<0) or reference_load<=0:raise ValueError('Nonnegative, same-shape axle loads/counts and positive reference required')
    return float(np.sum(counts*(loads/reference_load)**exponent))

def main():
    out=HERE/'fourth_power_001';out.mkdir(exist_ok=False)
    src=ROOT/'fem_validation_29_AA01_CN2_201804_202212/extracts/TRAFFIC/TRF_ESAL_COMPUTED.csv'
    data=pd.read_csv(src)
    assert data.STATE_CODE.eq(29).all() and data.SHRP_ID.eq('AA01').all()
    data['equivalent_standard_axles']=1000*data.KESAL_YEAR
    data['transformation']='kESAL to ESAL only; no second fourth-power weighting'
    data.to_csv(out/'RECORDED_ANNUAL_ESAL.csv',index=False)
    assert equivalent_repetitions([80,160],[1,1])==17.
    assert np.isclose(equivalent_repetitions([80],[1])/equivalent_repetitions([8],[1]),10000.,rtol=1e-14)
    # These fixtures are arithmetic illustrations, never measured LTPP vehicles.
    fixtures=[dict(load_ratio=r,relative_fourth_power_damage=r**4,classification='illustrative arithmetic; not a measured traffic record') for r in [.5,1.,1.5,2.,10.]]
    contract=dict(user_reference='empirical fourth-power axle-load rule',equation='D4=sum n_i (P_i/P_ref)^4',standard_reference_kN=80.,use='traffic-equivalence comparator and load-tail sensitivity; not a universal fatigue or rutting constitutive law',existing_ESAL_rule='Do not fourth-power-weight recorded ESAL/kESAL again',actual_mechanics_rule='If physical axle loads are used directly in nonlinear FEM, apply loads/counts to the material model; do not multiply the response by a second empirical damage factor',axle_group_rule='Single/tandem/tridem/quad semantics and units must be established separately; no blanket grouping conversion',tail_rule='Use sum of load powers, never power of mean load; retain missing/overflow mass and units as unresolved',current_NALS_status='native bins retained; release-specific units/support unresolved; no computed measured fourth moments claimed',fatigue_rutting_scope='Fatigue cracking and permanent deformation require separate response/law evidence; fourth power does not establish which mechanism dominates this section',vehicle_comparison='A 10:1 axle-load ratio gives 10000:1 under this approximation; actual truck/car ratios require axle configurations and loads',fixtures=fixtures,sources=[{'title':'FHWA Traffic Monitoring Guide 2022, traffic methodologies','url':'https://www.fhwa.dot.gov/policyinformation/tmguide/tmg_2022/traffic-data-methodologies.cfm'},{'title':'FHWA LTPP SHRP midcourse assessment, fourth-power discussion','url':'https://infopave.fhwa.dot.gov/InfoPave_Repository/Reports/A20%20-%20Program%20Documentation/A20_40%20-%20Strategic%20Highway%20Research%20Program%20LTPP%20Reports/SHRP-91-514.pdf'},{'title':'FHWA-HRT-13-090 chapter4, distress-specific loading factors','url':'https://www.fhwa.dot.gov/publications/research/infrastructure/pavements/ltpp/13090/004.cfm'}],recorded_traffic_source=str(src.relative_to(ROOT)),recorded_traffic_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),arithmetic_tests_pass=True,field_constitutive_validation=False)
    (out/'CONTRACT.json').write_text(json.dumps(contract,indent=2));print(json.dumps(dict(arithmetic_tests_pass=True,recorded_annual_rows=len(data),existing_ESAL_not_reweighted=True),indent=2))

if __name__=='__main__':main()
