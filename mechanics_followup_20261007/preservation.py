import hashlib, json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=Path(__file__).parent/'outputs'

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def snapshot():
    paths=[]
    for dirname in ('forecast_audit_20261007','pde_pinn_elastic/interface_research','pde_pinn_elastic/src','pde_pinn_elastic/results'):
        paths.extend(p for p in (ROOT/dirname).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    from forecast_audit_20261007.run import RAW
    paths.extend(RAW)
    paths.extend((ROOT/'ablation_study/outputs/confirmation_two_anchor_evaluation_corrected_keys').rglob('*'))
    records={str(p.relative_to(ROOT)):digest(p) for p in paths if p.is_file()}
    path=OUT/'preserved_inputs.json'
    if path.exists():
        original=json.loads(path.read_text()); changes=[name for name,value in original.items() if records.get(name)!=value]
        result=dict(files=len(original),changed=changes,passed=not changes)
        (OUT/'preservation_verification.json').write_text(json.dumps(result,indent=2));print(result)
    else:path.write_text(json.dumps(records,indent=2));print('snapshotted',len(records))

if __name__=='__main__':snapshot()
