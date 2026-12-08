"""Download two public original specimens only; preserve primary bytes/hashes."""
from pathlib import Path
import hashlib,json,requests,time
from .monitor import Storage
P=Path(__file__).parent;S=P/'sources'
def run():
 metadata=json.loads((S/'ntnu_CRA_UGM_files.json').read_text());records=[]
 with Storage('public_raw_specimen_acquisition') as storage:
  for item in metadata:
   if not item['filename'].endswith('.xlsx'):continue
   target=S/item['filename'];details=item['content_details']
   if not target.exists():
    response=requests.get(details['download_url'],stream=True,timeout=30);response.raise_for_status()
    with target.open('xb') as f:
     for block in response.iter_content(1<<18):
      f.write(block);storage.sample()
      if f.tell()>50_000_000:raise RuntimeError('Single public artifact exceeds 50 MB cap')
   sha=hashlib.sha256(target.read_bytes()).hexdigest();assert sha==details['sha256_hash']
   records.append(dict(source_url=details['download_url'],file=target.name,size_bytes=target.stat().st_size,sha256=sha,repository_sha256_verified=True,dataset_doi='10.17632/9kwjrxgvmy.1',download_unix_time=time.time(),licence='CC BY 4.0',role='calibration' if '01.xlsx' in target.name else 'untouched_specimen_validation'))
  (S/'download_manifest.json').write_text(json.dumps(records,indent=2))
 print(json.dumps(records,indent=2))
if __name__=='__main__':run()
