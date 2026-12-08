"""Independent saved-artifact audit; does not import the qualification script."""
from pathlib import Path
import json,hashlib,sys
import numpy as np
import pandas as pd
import scipy
P=Path(__file__).resolve().parent;O=P/'transverse_qualification_009_native_blockcg'
D=json.loads((O/'DECISION.json').read_text());protocol=json.loads((O/'PROTOCOL_BEFORE_RUN.json').read_text())
rows=[];datum_errors=[];algebraic=[]
for mode in [0,1]:
    for a,b,kind in [('L1_W96_D64','L2_W96_D64','mesh'),('L2_W192_D128','L2_W384_D256','domain')]:
        A=np.load(O/f'M{mode}_{a}.npz');B=np.load(O/f'M{mode}_{b}.npz')
        assert np.array_equal(A['points'],B['points']) and np.array_equal(A['layers'],B['layers'])
        for region in ['all']+[f'layer_{i}' for i in range(7)]:
            mask=np.ones(len(B['points']),bool) if region=='all' else B['layers']==int(region.split('_')[1])
            for quantity,sl in [('displacement',slice(0,3)),('strain',slice(3,9)),('stress',slice(9,15))]:
                aa=A['fields'][mask,sl];bb=B['fields'][mask,sl]
                relative=float(np.linalg.norm(aa-bb)/max(np.linalg.norm(bb),1e-20))
                rows.append(dict(mode=mode,comparison=kind,region=region,quantity=quantity,relative=relative,passed=relative<=.02))
        relative=float(np.linalg.norm(A['surface_mm']-B['surface_mm'])/np.linalg.norm(B['surface_mm']));absolute=float(np.max(abs(A['surface_mm']-B['surface_mm'])))
        rows.append(dict(mode=mode,comparison=kind,region='surface',quantity='surface',relative=relative,absolute_mm=absolute,passed=relative<=.02 and absolute<=.05))
    for f in sorted(O.glob(f'M{mode}_*.npz')):
        A=np.load(f);expected=A['raw_fields'].copy()
        if mode==0:expected[:,:3]-=A['reference_displacement_m']
        datum_errors.append(float(np.max(abs(expected-A['fields']))))
        x=A['x'];raw=A['raw_surface_mm'];expected_surface=raw-raw[0]-(raw[-1]-raw[0])*(x-x[0])/(x[-1]-x[0])
        datum_errors.append(float(np.max(abs(expected_surface-A['surface_mm']))))
        check=json.loads(f.with_suffix('.json').read_text())['checks'];algebraic.append(max(check.values()))
source_ok=all(hashlib.sha256((P/f).read_bytes()).hexdigest()==v for f,v in protocol['source_sha256'].items())
ledger=json.loads((O/'PROCESS_LEDGER.json').read_text());resources_ok=len(ledger)==10 and all(r['exit_code']==0 and r['stop_reason'] is None and r['peak_sampled_RSS_bytes']<=3*1024**3 for r in ledger)
passed=bool(D['passed'] and all(r['passed'] for r in rows) and max(datum_errors)<1e-12 and max(algebraic)<=1e-8 and source_ok and resources_ok)
pd.DataFrame(rows).to_csv(P/'NATIVE_MODAL_INDEPENDENT_CONVERGENCE.csv',index=False)
result=dict(passed=passed,scope='synthetic unloaded modal elastic operator, zero and first longitudinal mode, native displacement datum and endpoint-normalized surface',cases=len(ledger),source_seals_passed=source_ok,resource_ledgers_passed=resources_ok,max_algebraic_error=max(algebraic),max_datum_reconstruction_error=max(datum_errors),max_required_relative_error=max(r['relative'] for r in rows),peak_sampled_RSS_GiB=max(r['peak_sampled_RSS_bytes'] for r in ledger)/1024**3,absolute_fixed_bottom_datum_qualified=False,loaded_traffic_contact_qualified=False,irreversible_FEM_evolution_qualified=False,measurement_registration_validated=False,profile_fits=0,field_validation=False,versions=dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__))
(P/'NATIVE_MODAL_VERIFICATION.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2));assert passed
