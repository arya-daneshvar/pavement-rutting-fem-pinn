"""Verify consulted historical bytes and seal current implementation/output manifests."""
from runtime import *
if __name__=='__main__':
 manifest=json.loads((O/'FULL_INPUT_MANIFEST.json').read_text());changed=[k for k,v in manifest.items() if not (ROOT/k).exists() or sha(ROOT/k)!=v['sha256']];save('FULL_PRESERVATION_AFTER.json',{'checked_sources':len(manifest),'changed_sources':changed,'pass':not changed});assert not changed,changed
 code={str(p.relative_to(O)):sha(p) for p in O.glob('*.py')};save('CODE_MANIFEST.json',code)
 outputs={str(p.relative_to(O)):{'sha256':sha(p),'bytes':p.stat().st_size} for p in O.rglob('*') if p.is_file() and p.suffix not in ['.pyc'] and p.name not in ['OUTPUT_MANIFEST.json']};save('OUTPUT_MANIFEST.json',outputs);print('Unchanged historical sources:',len(manifest),'outputs:',len(outputs))
