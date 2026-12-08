from pathlib import Path
import sys,subprocess,json,time,re,hashlib
P=Path(__file__).resolve().parent;OUT=P/'modal_history_split_001'
OUT.mkdir(exist_ok=False)
assert json.loads((P/'NATIVE_MODAL_VERIFICATION.json').read_text())['passed']
assert json.loads((P/'maxwell_material_point_001/VERIFICATION.json').read_text())['passed']
protocol=dict(scope='synthetic integration smoke, load10/rest20/reload10; generic clock; coarse mesh only; not a field qualification',cases=[[0,4],[0,8],[0,16],[1,4],[1,8],[1,16]],eta_AC_Pa_clock=1e11,kappa_over_eta=10.,foundation='elastic',resource=dict(RSS_GiB=3.,swap_growth_MiB=128.,wall_seconds_per_child=180),source_sha256={f:hashlib.sha256((P/f).read_bytes()).hexdigest() for f in ['modal_history_split_state.py','verify_modal_history_split.py','transverse_fourier_split_state.py','maxwell_state.py','native_profile_operator.py','native_profile_split_state.py']})
(OUT/'PROTOCOL_BEFORE_RUN.json').write_text(json.dumps(protocol,indent=2));ledger=[]
for mode,n in protocol['cases']:
 tag=f'M{mode}_N{n}'
 with (OUT/f'{tag}.log').open('w') as f:
  p=subprocess.Popen([sys.executable,str(P/'verify_modal_history_split.py'),str(mode),str(n)],stdout=f,stderr=subprocess.STDOUT)
  start=time.monotonic();peak=0;reason=None;swap0=float(re.search(r'used = ([0-9.]+)M',subprocess.check_output(['sysctl','vm.swapusage'],text=True)).group(1))
  while p.poll() is None:
   rss=subprocess.run(['ps','-o','rss=','-p',str(p.pid)],capture_output=True,text=True).stdout.strip()
   if rss:peak=max(peak,int(rss)*1024)
   swap=float(re.search(r'used = ([0-9.]+)M',subprocess.check_output(['sysctl','vm.swapusage'],text=True)).group(1))
   if peak>3*1024**3:reason='RSS cap'
   if swap-swap0>128:reason='swap growth cap'
   if time.monotonic()-start>180:reason='wall cap'
   if reason:
    p.terminate()
    try:p.wait(timeout=5)
    except subprocess.TimeoutExpired:p.kill();p.wait()
    break
   time.sleep(.3)
 ledger.append(dict(mode=mode,n=n,pid=p.pid,exit_code=p.returncode,peak_RSS_bytes=peak,stop_reason=reason));(OUT/'PROCESS_LEDGER.json').write_text(json.dumps(ledger,indent=2))
 if p.returncode:
  (OUT/'DECISION.json').write_text(json.dumps(dict(passed=False,reason=reason or 'child failure',field_profile_fit_allowed=False),indent=2));sys.exit(1)
 print((OUT/f'{tag}.json').read_text()[:400],flush=True)
(OUT/'SMOKE_COMPLETED.json').write_text(json.dumps(dict(completed_cases=len(ledger),spatially_qualified=False,field_profile_fit_allowed=False),indent=2))
