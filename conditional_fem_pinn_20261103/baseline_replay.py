"""Replay existing comparator checkpoints without replacing their old audit."""
from pathlib import Path
import hashlib,json
H=Path(__file__).resolve().parent;R=H.parent
def main():
 source=R/'multisection_field_20261102/verify.py';out=H/'BASELINE_REPLAY.json'
 if out.exists():raise FileExistsError(out)
 code=source.read_text();needle="(H/'VERIFICATION.json')"
 assert code.count(needle)==1
 scope=dict(__file__=str(source),__name__='existing_baseline_replay',__output__=out)
 exec(compile(code.replace(needle,'__output__'),str(source),'exec'),scope)
 result=json.loads(out.read_text());result['verifier_source_sha256']=hashlib.sha256(source.read_bytes()).hexdigest()
 result['note']='New computational replay; original verification file and checkpoints unchanged'
 out.write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
