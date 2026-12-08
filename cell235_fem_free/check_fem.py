"""Time and compare one fresh, off-grid 3D FEM response scenario."""
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from predict import X, register, response

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'mnroad_cell235_fem_20261128'))
import mechanics

model = json.loads((HERE/'model.json').read_text())
params = np.array([.40, 45., 132.])
temperature = 27.5
mechanics.LEVELS = [temperature]
start = perf_counter()
mesh = mechanics.truck_mesh(refine='xz')
f = mechanics.truck_load(mesh)
curves, checks, _ = mechanics.kernels(mesh, f, params)
elapsed = perf_counter()-start
exact = register(np.interp(X, mechanics.X, curves[0]))
inputs = mechanics.moduli(params, 20)[None]
temperature_inputs = np.array([temperature])
start = perf_counter()
for _ in range(1000):
    pred = response(model, inputs, temperature_inputs)[0]
runtime = (perf_counter()-start)/1000
error = pred-exact
result = dict(fem_seconds=elapsed, response_seconds=runtime, speedup=elapsed/runtime,
              profile_rmse_mm=np.sqrt(np.mean(error**2)),
              relative_l2=np.linalg.norm(error)/np.linalg.norm(exact), diagnostics=checks)
print(json.dumps(result, indent=2))
(HERE/'fresh_fem_check.json').write_text(json.dumps(result, indent=2))
