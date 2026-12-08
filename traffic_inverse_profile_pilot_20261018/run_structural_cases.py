"""Sequential resource-supervised structural runs; never a fit, no observed outcomes."""
from runtime import *
import subprocess,sys,psutil,time,json

def execute(name,args):
 out=O/'numerics';out.mkdir(exist_ok=True);log=O/f'numerics_{name}.log';base_swap=psutil.swap_memory().used;maxswap=base_swap;maxrss=0;growth_since=None;start=time.monotonic();reason=None
 with log.open('w') as f:
  proc=subprocess.Popen([sys.executable,str(O/'qualify_numerics.py'),'--case',name,*args],stdout=f,stderr=subprocess.STDOUT,env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'})
  while proc.poll() is None:
   try:
    rss=psutil.Process(proc.pid).memory_info().rss;maxrss=max(maxrss,rss);swap=psutil.swap_memory().used;maxswap=max(maxswap,swap)
    if swap-base_swap>128*1024**2:
     if growth_since is None:growth_since=time.monotonic()
    else:growth_since=None
    if rss>6*1024**3:reason='6 GiB RSS limit'
    elif growth_since is not None and time.monotonic()-growth_since>15:reason='sustained swap growth >128 MiB for 15 s'
    elif time.monotonic()-start>3600:reason='single-case safety timeout before 4 h stage cap'
    if reason:proc.terminate();proc.wait(timeout=15);break
   except psutil.NoSuchProcess:break
   time.sleep(1)
  code=proc.wait()
 result={'case':name,'returncode':code,'wall_seconds':time.monotonic()-start,'measured_peak_RSS_bytes':maxrss,'swap_growth_bytes':maxswap-base_swap,'abort_reason':reason,'log':str(log.relative_to(O))}
 save('numerics/'+name+'_supervision.json',result);print(json.dumps(result),flush=True)
 return code==0
if __name__=='__main__':
 name=sys.argv[1];execute(name,sys.argv[2:])
