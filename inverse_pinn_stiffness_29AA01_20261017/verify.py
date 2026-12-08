"""Independent assembly, physical derivatives, data split, and seal checks."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
from fem import Model,B_matrix,shape,C_matrix,NU,ROOT
from src.fem.axisymmetric import AxisymmetricMesh,ElasticLayer,solve_axisymmetric,_surface_load_vector

P=Path(__file__).resolve().parent
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    # Arbitrary affine fields on a skew Q4, including nonconstant hoop strain.
    coords=np.array([[.7,.1],[1.4,.15],[1.6,.8],[.8,1.]])
    A=np.array([[.03,-.011],[.017,-.02]]);b=np.array([.004,.007]);q=np.array([.213,-.317])
    B,_,r,N=B_matrix(coords[None],q);uv=coords@A.T+b
    expected=np.array([A[0,0],A[1,1],(N@uv[:,0])/r[0],A[0,1]+A[1,0]])
    skew_error=float(abs(B[0]@uv.ravel()-expected).max())
    # Physical finite differences via inverse map, independent of derivative formula.
    x=N@coords;eps=1e-6;derivatives=[]
    def inverse_map(target):
        a=q.copy()
        for _ in range(8):
            n,dn=shape(a);a-=np.linalg.solve((dn.T@coords).T,n@coords-target)
        return shape(a)[0]@uv
    for axis in range(2):
        delta=np.eye(2)[axis]*eps;derivatives.append((inverse_map(x+delta)-inverse_map(x-delta))/(2*eps))
    physical_fd_error=float(abs(np.array(derivatives).T-A).max())
    # Independent historical element-by-element assembly on the identical rectangular mesh.
    m=Model(0,4.);E=np.array([8000,9000,10000,11000,12000,100,80.]);s=m.solve(E)
    nr=len(m.r)-1;nz=len(m.z)-1;top=np.arange(nr+1);axis=np.arange(0,len(m.nodes),nr+1)
    mesh=AxisymmetricMesh(m.nodes,m.e,m.layer,m.r,m.z,np.r_[0,.05334,.09144,.11684,.18034,.26416,.381,4.],top,np.arange(nz*(nr+1),(nz+1)*(nr+1)),axis,axis+nr)
    layers=[ElasticLayer(str(i),float(t),float(e*1e6),float(nu)) for i,(t,e,nu) in enumerate(zip(np.diff(mesh.layer_bounds_m),E,NU))]
    independent=solve_axisymmetric(mesh,layers,pressure_pa=600e3,contact_radius_m=.15)
    u2=independent.displacement_m.ravel();solution_error=float(np.linalg.norm(s['u']-u2)/np.linalg.norm(u2))
    # Analytic load + constitutive checks; raw fields, no stress recovery/smoothing.
    load,_=_surface_load_vector(mesh,600e3,.15);load_error=float(np.linalg.norm(load-m.force)/np.linalg.norm(load))
    strain=np.array([.01,-.02,.003,.004]);energy=float(strain@C_matrix(np.array(80e6),np.array(.35))@strain)
    manifest=json.loads((P/'INPUT_MANIFEST.json').read_text());unchanged={name:digest(ROOT/name)==info['sha256'] for name,info in manifest.items()}
    basins=pd.read_csv(P/'SELECTED_BASINS.csv');split=json.loads((P/'DATA_SPLIT.json').read_text())
    no_future=not basins.date.astype(str).str.startswith('2022').any()
    disjoint=not (set(split['calibration_stations_m'])&set(split['spatial_evaluation_stations_m']))
    conv=pd.read_csv(P/'CONVERGENCE.csv');required=conv[conv.comparison.isin(['mesh_medium_fine','domain_32_64'])]
    gate_replay=bool(required.relative_L2.le(.02).all())
    decision=json.loads((P/'NUMERICAL_DECISION.json').read_text())
    out=dict(skew_general_affine_error=skew_error,physical_finite_difference_error=physical_fd_error,independent_assembly_displacement_relative=solution_error,independent_load_relative=load_error,positive_strain_energy_density=energy,source_seals_unchanged=unchanged,no_2022_in_selected_observations=no_future,spatial_split_disjoint=disjoint,numerical_gate_replay=gate_replay,numerical_decision_consistent=gate_replay==decision['pass_gate'])
    out['verification_pass']=bool(skew_error<1e-10 and physical_fd_error<1e-8 and solution_error<1e-8 and load_error<1e-12 and energy>0 and all(unchanged.values()) and no_future and disjoint and out['numerical_decision_consistent'])
    (P/'VERIFICATION.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
    if not out['verification_pass']:raise SystemExit(1)
if __name__=='__main__':main()
