"""Task-only storage footprint and disk reserve sampled during each stage."""
from pathlib import Path
import json,shutil,threading,time
ROOT=Path(__file__).parent
class Storage:
 def __init__(self,stage):self.stage=stage;self.samples=[];self.stop=threading.Event()
 def sample(self):
  size=sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())
  free=shutil.disk_usage(ROOT).free
  self.samples.append(dict(stage=self.stage,time_unix=time.time(),task_bytes=size,free_bytes=free))
  if size>30_000_000_000 or free<10_000_000_000:raise RuntimeError('Storage cap/reserve failed')
 def loop(self):
  while not self.stop.wait(.5):self.sample()
 def __enter__(self):
  self.sample();self.thread=threading.Thread(target=self.loop,daemon=True);self.thread.start();return self
 def __exit__(self,*args):
  self.stop.set();self.thread.join();self.sample();p=ROOT/'storage_samples.json'
  old=json.loads(p.read_text()) if p.exists() else []
  p.write_text(json.dumps(old+self.samples,indent=2))
