"""Bounded process supervisor; preserve failures and live-process evidence."""
from pathlib import Path
import json,subprocess,sys,time,re
HERE=Path(__file__).resolve().parent

def main():
    output=HERE/'fwd_inverse_process_002_subgrade.json'
    if output.exists():raise RuntimeError('Preserve earlier process ledger')
    baseline=float(re.search(r'used = ([0-9.]+)M',subprocess.check_output(['sysctl','vm.swapusage'],text=True)).group(1))
    start=time.monotonic();peak=0;stop=None
    with (HERE/'fwd_inverse_002_subgrade.log').open('w') as log:
        process=subprocess.Popen([sys.executable,str(HERE/'run_fwd_subgrade.py')],stdout=log,stderr=subprocess.STDOUT)
        while process.poll() is None:
            rss=subprocess.run(['ps','-o','rss=','-p',str(process.pid)],capture_output=True,text=True).stdout.strip()
            if rss:peak=max(peak,int(rss)*1024)
            swap=float(re.search(r'used = ([0-9.]+)M',subprocess.check_output(['sysctl','vm.swapusage'],text=True)).group(1))
            if peak>2*1024**3:stop='2 GiB RSS cap'
            if swap-baseline>128:stop='128 MiB swap-growth cap'
            if time.monotonic()-start>930:stop='930 s supervisory wall cap'
            state=dict(pid=process.pid,state='running',peak_sampled_RSS_bytes=peak,elapsed_seconds=time.monotonic()-start,swap_growth_MiB=swap-baseline,stop_reason=stop)
            output.write_text(json.dumps(state,indent=2))
            if stop:
                process.terminate()
                try:process.wait(timeout=5)
                except subprocess.TimeoutExpired:process.kill();process.wait()
                break
            time.sleep(.5)
    state.update(state='terminal',exit_code=process.returncode,elapsed_seconds=time.monotonic()-start)
    output.write_text(json.dumps(state,indent=2));print(json.dumps(state,indent=2))

if __name__=='__main__':main()
