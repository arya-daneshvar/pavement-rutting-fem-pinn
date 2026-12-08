"""Detect delayed collection of dynamically defined solver classes."""
from pathlib import Path
import gc,weakref,json
import numpy as np
from transverse_fourier_variational_fast import Model,constitutive
P=Path(__file__).resolve().parent;out=P/'factor_lifetime_001';out.mkdir(exist_ok=False)
def class_reference(op):
    f=op['linear_solve'];cells=dict(zip(f.__code__.co_freevars,[c.cell_contents for c in f.__closure__]))
    r=cells['real_solve'];cells=dict(zip(r.__code__.co_freevars,[c.cell_contents for c in r.__closure__]))
    return weakref.ref(type(cells['lu']))
gc.collect();gc.disable()
try:
 m=Model(0,12,8,k=0);op=m.operator(constitutive(np.full(7,1e8)))
 reference=class_reference(op);del op
 before=reference() is not None;collected=gc.collect();after=reference() is not None
 result=dict(solver_class_alive_after_operator_release=before,solver_class_alive_after_explicit_gc=after,gc_collected_objects=collected,conclusion='Dynamically defined BlockSolve class forms a class/MRO cycle; method closure retains matrices and preconditioner factors until cyclic GC runs' if before and not after else 'Hypothesis not established',measured_profiles_used=False)
 (out/'DIAGNOSIS.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
finally:gc.enable()
