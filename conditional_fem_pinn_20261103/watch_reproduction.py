"""Observe the existing fresh-run PID, then check terminal artifacts once."""
from pathlib import Path
import subprocess,time,sys,os
H=Path(__file__).resolve().parent
def main():
 pid=int(sys.argv[1]);name=sys.argv[2]
 while True:
  p=subprocess.run(['ps','-p',str(pid),'-o','command='],capture_output=True,text=True)
  if p.returncode or 'reproduce.py' not in p.stdout or name not in p.stdout:break
  time.sleep(20)
 subprocess.run([sys.executable,str(H/'check_reproduction.py'),name],cwd=H.parent,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'),check=True)
if __name__=='__main__':main()
