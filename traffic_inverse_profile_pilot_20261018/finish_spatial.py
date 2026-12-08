"""Retry finest preflight in isolation; no threshold or mesh change."""
import psutil,time
from run_structural_cases import execute
from runtime import *
while True:
 active=[]
 for p in psutil.process_iter(['pid','cmdline']):
  try:
   if any(Path(a).name=='continue_qualification.py' for a in (p.info['cmdline'] or [])):active.append(p.pid)
  except psutil.Error:pass
 if not active:break
 time.sleep(1)
print('ISOLATED FINEST RETRY',flush=True)
execute('mesh2_isolated',['--level','2'])
