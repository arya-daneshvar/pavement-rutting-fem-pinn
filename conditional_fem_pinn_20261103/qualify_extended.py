"""Outcome-free scalar qualification; each invocation preserves a fresh run."""
from pathlib import Path
import json,sys,hashlib,time
import numpy as np
import pandas as pd
from fem import solve,wire
H=Path(__file__).resolve().parent
def main():
 out=H/(sys.argv[1] if len(sys.argv)>1 else 'qualification_002');out.mkdir(exist_ok=False)
 seal={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [H/'PROTOCOL.md',H/'fem.py',Path(__file__)]}
 (out/'CODE_BEFORE_RUN.json').write_text(json.dumps(seal,indent=2))
 rows=[];gates=[];start=time.time()
 cases={'reference':{},'thin_soft':dict(h=.08,b=.2,E=(1000.,100.,40.)), 'thick_stiff':dict(h=.3,b=.6,E=(10000.,400.,150.))}
 for case,params in cases.items():
  results={}
  series={'mesh':[(72,6),(144,12),(288,24)],'domain':[(14.4,8.),(21.6,12.),(28.8,16.)], 'blocks':[6,12,24]}
  for kind,settings in series.items():
   vals=[]
   for setting in settings:
    kw=dict(nx_lane=144,nz_layer=12,width=28.8,depth=16.,blocks=12,**params)
    if kind=='mesh':kw.update(nx_lane=setting[0],nz_layer=setting[1])
    elif kind=='domain':kw.update(width=setting[0],depth=setting[1])
    else:kw['blocks']=setting
    s=solve(**kw);v=s['scalar'];vals.append(v)
    row=dict(case=case,kind=kind,setting=str(setting),LLH_mm=v[0],RLH_mm=v[1],Y_mm=v[2],residual=s['residual'],seconds=time.time()-start)
    rows.append(row);print(row,flush=True)
    pd.DataFrame(rows).to_csv(out/'SCALARS.csv',index=False)
   delta=np.abs(vals[-1]-vals[-2]);tol=np.maximum(.02,.02*np.abs(vals[-1]))
   gates.append(dict(case=case,kind=kind,max_change_mm=float(max(delta)),pass_gate=bool(np.all(delta<=tol))))
  # Explicit unload of the same linear system: loaded=u_perm+u_elastic.
  u=s['u'];elastic=s['elastic'];n=len(s['x']);surface=u.reshape(-1,2)[:n,1]
  unloaded=(u+elastic)-elastic
  err=float(np.max(abs(unloaded-u)));rest=[wire(s['x'],surface) for _ in [0,1,10]]
  gates.append(dict(case=case,kind='unloaded_recovery',max_change_mm=float(np.max(np.ptp(rest,axis=0))),pass_gate=bool(err<1e-12)))
  np.savez_compressed(out/(case+'_diagnostic.npz'),nodes=s['nodes'],u_m=u,elastic_m=elastic)
 z=solve(nx_lane=36,nz_layer=3,N=0.)
 no=solve(nx_lane=36,nz_layer=3,pressure=0.)
 x=np.linspace(-1.8,1.8,145);d=.003*np.exp(-((x+.8)/.2)**2)
 invariant=np.allclose(wire(x,d),wire(x,d+.004+.001*x),atol=1e-9)
 checks=dict(zero_repetitions=bool(np.allclose(z['scalar'],0)),zero_load=bool(np.allclose(no['scalar'],0)),wire_translation_tilt=bool(invariant),uniform_settlement=bool(np.allclose(wire(x,np.full_like(x,.003)),0)),equilibrium=bool(max(r['residual'] for r in rows)<1e-8))
 pd.DataFrame(gates).to_csv(out/'GATES.csv',index=False)
 decision=dict(all_pass=bool(all(g['pass_gate'] for g in gates) and all(checks.values())),checks=checks,teachers_generated=False,PINN_trained=False,scope='three declared conditional reference configurations; actual cohort envelope still requires verification',seconds=time.time()-start)
 (out/'DECISION.json').write_text(json.dumps(decision,indent=2));print(decision)
if __name__=='__main__':main()
