"""Run remaining independent low-memory diagnostics, bounded by 18 attempts total.
A failed mesh gate prevents a library/field fit; remaining diagnostics explain the failure.
"""
from run_structural_cases import execute
from runtime import *
import time
# Earlier: first implementation error, mesh0, interrupted mesh1, isolated mesh1 retry,
# mesh2 headroom rejection = five preserved attempts. Count all conservatively.
cases=[('time_half',['--level','0','--dt-multiplier','.5']),('time_quarter',['--level','0','--dt-multiplier','.25']),('width12',['--level','0','--width','12']),('width16',['--level','0','--width','16']),('depth8',['--level','0','--depth','8']),('depth12',['--level','0','--depth','12']),('length24',['--level','0','--length','24']),('length48',['--level','0','--length','48']),('joint',['--level','0','--width','16','--depth','12','--length','48']),('kernel_reference',['--level','0','--kernel']),('coupled_high',['--level','0','--A','.001']),('kernel_high',['--level','0','--A','.001','--kernel']),('coupled_low',['--level','0','--A','1e-7']),('kernel_low',['--level','0','--A','1e-7','--kernel'])]
start=time.monotonic();done=[]
for name,args in cases:
 if time.monotonic()-start>14400:record('structural','stage_time_stop');break
 if (O/'numerics'/f'{name}.json').exists():continue
 ok=execute(name,args);done.append({'case':name,'completed':ok});save('STRUCTURAL_QUEUE.json',{'initial_attempts':5,'initial_trajectories_started':4,'additional_attempts':done,'structural_trajectory_cap':18,'preallocation_rejections_count_as_solves':False})
 if not ok:
  detail=json.loads((O/'numerics'/f'{name}_supervision.json').read_text())
  if detail['abort_reason'] and 'swap' in detail['abort_reason']:record('structural','swap_stop');break
print('QUEUE COMPLETE',done,flush=True)
