"""Observe an existing teacher PID, then execute only gated downstream stages."""
from pathlib import Path
import subprocess,sys,time,json,os
H=Path(__file__).resolve().parent
def main():
 pid=int(sys.argv[1]);env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
 while True:
  p=subprocess.run(['ps','-p',str(pid),'-o','command='],capture_output=True,text=True)
  if p.returncode or 'conditional_fem_pinn_20261102/teachers.py teachers_001' not in p.stdout:break
  time.sleep(20)
 # pinn.py independently checks every expected cycle has a terminal status.
 for name,args in [('pinn.py',['pinn_001']),('sensitivity.py',[])]:
  print('starting',name,flush=True)
  subprocess.run([sys.executable,str(H/name),*args],cwd=H.parent,env=env,check=True)
 (H/'PIPELINE_COMPUTE_COMPLETED.json').write_text(json.dumps(dict(stages=['teachers_001','pinn_001','sensitivity_001'],report_and_verification_complete=False),indent=2))
if __name__=='__main__':main()
