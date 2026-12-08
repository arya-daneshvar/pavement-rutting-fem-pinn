"""Execute this fresh run; each stage refuses existing terminal outputs."""
from pathlib import Path
import subprocess,sys,os,json,hashlib
H=Path(__file__).resolve().parent
def main():
 env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
 stages=[('equivalence.py',[]),('prepare.py',['cohort_001']),('prepare.py',['cohort_002','--estimated']),('evidence.py',[]),('baseline_replay.py',[]),('qualify.py',['qualification_001']),('qualify_extended.py',['qualification_002']),('diagnostics.py',[]),('teachers.py',['teachers_001']),('pinn.py',['pinn_001']),('sensitivity.py',[]),('report.py',[]),('verify.py',[]),('finalize.py',[])]
 receipt_path=H/'STAGE_RECEIPTS.json'
 receipts=json.loads(receipt_path.read_text()) if receipt_path.exists() else {}
 for index,(script,args) in enumerate(stages):
  key=str(index);source_hash=hashlib.sha256((H/script).read_bytes()).hexdigest()
  if key in receipts:
   assert receipts[key]['script']==script and receipts[key]['args']==args and receipts[key]['source_sha256']==source_hash
   print('verified completed stage',index,script,flush=True);continue
  if script=='teachers.py':
   assert json.loads((H/'qualification_002/DECISION.json').read_text())['all_pass']
   if not (H/'traffic_source_001/RESULT.json').exists():
    with (H/'traffic_source_auto.log').open('x') as log:
     subprocess.run([sys.executable,str(H/'traffic_source.py')],cwd=H.parent,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
  print('starting',script,flush=True)
  if script=='equivalence.py' and not (H/'ASSEMBLER_EQUIVALENCE_REPLAY.json').exists():
   with (H/'assembly_matrix_check_auto.log').open('x') as log:
    subprocess.run([sys.executable,str(H/'assembly_matrix_check.py')],cwd=H.parent,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
  log_path=H/(f'stage_{index:02d}_'+script+'.log')
  attempt=1
  while log_path.exists():
   attempt+=1;log_path=H/(f'stage_{index:02d}_'+script+f'.attempt_{attempt:02d}.log')
  with log_path.open('x') as log:
   subprocess.run([sys.executable,str(H/script),*args],cwd=H.parent,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
  receipts[key]=dict(script=script,args=args,source_sha256=source_hash,completed=True)
  receipt_path.write_text(json.dumps(receipts,indent=2))
 (H/'PIPELINE_REVIEW_READY.json').write_text(json.dumps(dict(computational_stages_complete=True,independent_verification_complete=True,root_completion_audit_still_required=True),indent=2))
if __name__=='__main__':main()
