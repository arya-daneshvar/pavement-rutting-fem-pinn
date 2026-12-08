"""Full fresh experiment in a new sibling directory, retaining source artifacts.

Usage: python3 conditional_fem_pinn_20261103/reproduce.py NAME
Requires the unchanged source datasets under the same workspace root.
"""
from pathlib import Path
import shutil,sys,subprocess,os,json
H=Path(__file__).resolve().parent
def main():
 if len(sys.argv)!=2 or Path(sys.argv[1]).name!=sys.argv[1]:raise ValueError('Supply a new sibling directory basename')
 out=H.parent/sys.argv[1];out.mkdir(exist_ok=False)
 for p in H.iterdir():
  if p.is_file() and p.suffix in ['.py','.md','.txt'] and p.name not in ['FINAL_REPORT.md','COMPLETION_AUDIT.md']:shutil.copy2(p,out/p.name)
 env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
 stages=[('equivalence.py',[]),('prepare.py',['cohort_001']),('prepare.py',['cohort_002','--estimated']),('evidence.py',[]),('baseline_replay.py',[]),('qualify.py',['qualification_001']),('qualify_extended.py',['qualification_002']),('diagnostics.py',[]),('teachers.py',['teachers_001']),('pinn.py',['pinn_001']),('sensitivity.py',[]),('report.py',[]),('verify.py',[]),('finalize.py',[])]
 stages.insert(0,('assembly_matrix_check.py',[]))
 stages.insert(next(i for i,(name,args) in enumerate(stages) if name=='evidence.py')+1,('traffic_source.py',[]))
 stages.append(('deliver.py',[]))
 for index,(script,args) in enumerate(stages):
  if script=='teachers.py':
   decision=json.loads((out/'qualification_002/DECISION.json').read_text())
   if not decision['all_pass']:raise RuntimeError('Reference numerical gate failed; teachers not permitted')
  with (out/(f'stage_{index:02d}_'+script+'.log')).open('x') as log:
   subprocess.run([sys.executable,str(out/script),*args],cwd=H.parent,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
 print(out)
if __name__=='__main__':main()
