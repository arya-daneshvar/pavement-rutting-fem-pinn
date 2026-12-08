from pathlib import Path
import json,hashlib,time,resource,platform,os
O=Path(__file__).resolve().parent;ROOT=O.parent
START=time.monotonic()
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def save(name,value):
 p=O/name;p.parent.mkdir(exist_ok=True,parents=True);temp=p.with_suffix(p.suffix+'.tmp');temp.write_text(json.dumps(value,indent=2,default=lambda x:x.tolist() if hasattr(x,'tolist') else str(x),allow_nan=False)+'\n');temp.replace(p)
def record(stage,status,**kw):
 p=O/'EXECUTION_LEDGER.json';v=json.loads(p.read_text()) if p.exists() else [];v.append(dict(stage=stage,status=status,elapsed_seconds=time.monotonic()-START,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,**kw));save(p.name,v)
def register(paths):
 p=O/'FULL_INPUT_MANIFEST.json';v=json.loads(p.read_text()) if p.exists() else {}
 for source in paths:
  source=Path(source).resolve();key=str(source.relative_to(ROOT));val={'sha256':sha(source),'bytes':source.stat().st_size}
  if key in v:assert v[key]==val,f'Input changed {key}'
  else:v[key]=val
 save(p.name,v)
def preflight(elements,ndof):
 import psutil,shutil
 vm=psutil.virtual_memory();mem=elements*8*6*24*8+elements*24*24*24+ndof*ndof*.35 # conservative sparse-factor estimate; measured before each actual factor
 result={'elements':elements,'DOF':ndof,'estimated_bytes':int(mem),'available_bytes':vm.available,'free_disk_bytes':shutil.disk_usage(O).free,'swap_used_bytes':psutil.swap_memory().used}
 result['allowed']=elements<=40000 and mem<min(6*1024**3,vm.available*.8) and result['free_disk_bytes']>10*1024**3
 save('RESOURCE_PREFLIGHT_LATEST.json',result)
 if not result['allowed']:raise MemoryError('Resource headroom gate failed: '+str(result))
 return result
