import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import json,sys,time,hashlib
import numpy as np
from transverse_fourier_split_state import Model,constitutive
from modal_history_split_state import History
from native_profile_split_state import observe
P=Path(__file__).resolve().parent;OUT=P/'modal_history_split_001'

def child(mode,n):
    start=time.monotonic();tag=f'M{mode}_N{n}'
    E=np.asarray(json.loads((P/'fwd_inputs_001/MATERIALS.json').read_text())['2018-04-24'])*1e6
    C=constitutive(E);m=Model(0,12,8,k=2*np.pi*mode/152.4)
    eta=np.r_[np.full(5,1e11),np.inf,np.inf]
    history=History(m,C,eta,10*eta,'synthetic clock unit')
    force=m.load();history.jump(force)
    for i in range(n):history.step(10/n)
    history.jump(np.zeros(m.nd));p_unload=history.p.copy();u_unload=history.u.copy();u_unload_low=history.u_low.copy()
    for i in range(2*n):history.step(10/n)
    p_rest=history.p.copy();u_rest=history.u.copy();u_rest_low=history.u_low.copy()
    # State transfer must reproduce the next step without resetting internal strain.
    checkpoint=history.checkpoint();history.step(10/n);continued=history.checkpoint()
    transferred=History(m,C,eta,10*eta,'synthetic clock unit');transferred.restore(checkpoint);transferred.step(10/n)
    history_for_transfer=transferred
    transfer=max(float(np.linalg.norm(history_for_transfer.p-continued['p'])/max(np.linalg.norm(continued['p']),1e-20)),float(np.linalg.norm(history_for_transfer.u-continued['u'])/max(np.linalg.norm(continued['u']),1e-20)),float(np.linalg.norm(history_for_transfer.u_low-continued['u_low'])/max(np.linalg.norm(continued['u_low']),1e-35)))
    del transferred,history_for_transfer
    history.restore(checkpoint);history.jump(force)
    for i in range(n):history.step(10/n)
    history.jump(np.zeros(m.nd))
    x=np.linspace(0,3.3,166);surface=observe(m,history.u,x,u_low=history.u_low)
    np.savez_compressed(OUT/f'{tag}.npz',x=x,surface_up_mm=surface,u=history.u,u_low=history.u_low,p=history.p,strain=history.eps,stress=history.sigma,p_unload=p_unload,p_rest=p_rest,u_unload=u_unload,u_rest=u_rest,u_unload_low=u_unload_low,u_rest_low=u_rest_low)
    assert len(history.records)==4*n+4
    metrics=dict(mode=mode,n=n,seconds=time.monotonic()-start,checkpoint_relative_error=transfer,rest_state_change_relative=float(np.linalg.norm(p_rest-p_unload)/max(np.linalg.norm(p_unload),1e-20)),rest_surface_change_mm=float(max(abs(observe(m,u_rest,x,u_low=u_rest_low)-observe(m,u_unload,x,u_low=u_unload_low)))),history_records=history.records,measured_profiles_used=False,spatially_qualified=False,field_validation=False)
    (OUT/f'{tag}.json').write_text(json.dumps(metrics,indent=2));print(json.dumps({k:v for k,v in metrics.items() if k!='history_records'}),flush=True)

if __name__=='__main__':child(int(sys.argv[1]),int(sys.argv[2]))
