"""Observe the existing compute pipeline, then evaluate and verify terminal outputs."""
from pathlib import Path
import subprocess,sys,time,json,os
H=Path(__file__).resolve().parent
def main():
 pid=int(sys.argv[1]);env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
 while True:
  p=subprocess.run(['ps','-p',str(pid),'-o','command='],capture_output=True,text=True)
  if p.returncode or 'conditional_fem_pinn_20261102/continue_pipeline.py 3124' not in p.stdout:break
  time.sleep(20)
 completed=json.loads((H/'PIPELINE_COMPUTE_COMPLETED.json').read_text())
 assert completed['stages']==['teachers_001','pinn_001','sensitivity_001']
 for name in ['report.py','verify.py','finalize.py']:
  print('starting',name,flush=True)
  subprocess.run([sys.executable,str(H/name)],cwd=H.parent,env=env,check=True)
 (H/'PIPELINE_REVIEW_READY.json').write_text(json.dumps(dict(computational_stages_complete=True,independent_verification_complete=True,human_readable_report_complete=True,root_completion_audit_still_required=True),indent=2))
if __name__=='__main__':main()
