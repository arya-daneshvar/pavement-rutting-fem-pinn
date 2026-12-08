"""Recompute saved scalar outputs without training or solving FEM."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from ablation_study.wire_rut import wire_reference_depths
out=Path(__file__).parent/'run_001'
targets=pd.read_csv(out/'FIELD_TARGETS.csv')
assert np.array_equal(targets.Y_mm,np.maximum(targets.LLH_DEPTH_WIRE_REF_MEAN,targets.RLH_DEPTH_WIRE_REF_MEAN))
mesh=pd.read_csv(out/'MESH_CHECKS.csv')
for row in mesh.itertuples():
    saved=np.load(out/f'FEM_{row.nx}x{row.nz}.npz');n=row.nx+1
    x=saved['nodes'][:n,0];u=saved['u_m'].reshape(-1,2)[:n,1]
    w=wire_reference_depths(x,-1000*u)
    assert np.isclose(w['MAX'],row.Y_mm,rtol=1e-12)
metrics=pd.read_csv(out/'PINN_METRICS.csv')
reference=np.load(out/'FEM_64x24.npz')['u_m']
for row in metrics.itertuples():
    f=pd.read_csv(out/f'FIELDS_seed_{row.seed}.csv');top=f.z_m.eq(0)
    w=wire_reference_depths(f.loc[top,'x_m'].to_numpy(),-1000*f.loc[top,'pinn_uz_m'].to_numpy())
    assert np.isclose(w['MAX'],row.Y_mm,rtol=1e-10)
    assert np.isclose(np.linalg.norm(f[['pinn_ux_m','pinn_uz_m']].to_numpy().ravel()-reference)/np.linalg.norm(reference),row.offgrid_field_relative_L2,rtol=1e-10)
    assert bool(row.all_gates_pass)==bool(row.offgrid_field_relative_L2<=.02 and row.training_force_relative_RMS<=.02 and row.scalar_relative_error<=.02)
result=dict(field_labels_recomputed=len(targets),FEM_scalar_recomputations=len(mesh),PINN_output_recomputations=len(metrics),passed=True,scope='Saved-label, displacement and scalar consistency; not independent physical validation')
(out/'VERIFICATION.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
