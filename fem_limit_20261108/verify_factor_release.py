from pathlib import Path
import gc,weakref,json,hashlib
import numpy as np
import transverse_fourier_variational_fast as old
import transverse_fourier_nocycle as new
P=Path(__file__).resolve().parent;out=P/'factor_release_002';out.mkdir(exist_ok=False)
def refs(op,kind):
 f=op['linear_solve'];cells=dict(zip(f.__code__.co_freevars,[c.cell_contents for c in f.__closure__]))
 f=cells['real_solve'];cells=dict(zip(f.__code__.co_freevars,[c.cell_contents for c in f.__closure__]));lu=cells['lu']
 if kind=='old':
  f=type(lu).solve;cells=dict(zip(f.__code__.co_freevars,[c.cell_contents for c in f.__closure__]));A=cells['A']
 else:A=lu.A
 return weakref.ref(A)
rows=[];gc.collect();gc.disable()
try:
 for kind,module in [('old',old),('new',new)]:
  m=module.Model(0,12,8,k=0);op=m.operator(module.constitutive(np.full(7,1e8)))
  reference=refs(op,kind);del op
  immediate=reference() is None;gc.collect();after=reference() is None
  rows.append(dict(implementation=kind,matrix_released_immediately=immediate,matrix_released_after_gc=after))
finally:gc.enable()
d=dict(passed=not rows[0]['matrix_released_immediately'] and rows[1]['matrix_released_immediately'] and all(r['matrix_released_after_gc'] for r in rows),cases=rows,source_sha256={f:hashlib.sha256((P/f).read_bytes()).hexdigest() for f in ['transverse_fourier_nocycle.py','transverse_fourier_variational_fast.py',Path(__file__).name]})
(out/'VERIFICATION.json').write_text(json.dumps(d,indent=2));print(json.dumps(d,indent=2));assert d['passed']
