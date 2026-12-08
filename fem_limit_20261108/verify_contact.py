"""Independent polynomial, derivative, work and half-space reference checks."""
from pathlib import Path
import json,hashlib
import numpy as np
from quadratic_axisym_contact_compact import Model,geometry,shape,patch_test
HERE=Path(__file__).resolve().parent

def main():
    out=HERE/'quadratic_independent_verification_003_contact'
    out.mkdir(exist_ok=False)
    # Independently construct the tensor Lagrange polynomial from root products.
    grid=np.array([-1.,0.,1.])
    polynomials=[]
    for k,node in enumerate(grid):
        others=np.delete(grid,k)
        polynomials.append(np.poly1d(np.poly(others)/np.prod(node-others)))
    rng=np.random.default_rng(1729);maxshape=0.;maxder=0.;maxstrain=0.
    rr,zz=np.meshgrid([.7,.95,1.2],[.1,.3,.5]);coords=np.c_[rr.ravel(),zz.ravel()]
    for _ in range(30):
        q=rng.uniform(-.8,.8,2)
        independent=np.array([b(q[1])*a(q[0]) for b in polynomials for a in polynomials])
        dn=np.array([[b(q[1])*np.polyder(a)(q[0]),np.polyder(b)(q[1])*a(q[0])] for b in polynomials for a in polynomials])
        N,d=shape(q);maxshape=max(maxshape,float(abs(N-independent).max()));maxder=max(maxder,float(abs(d-dn).max()))
        A=rng.normal(size=(2,2));v=rng.normal(size=2);uv=coords@A.T+v
        point=independent@coords
        expected=[A[0,0],A[1,1],(independent@uv[:,0])/point[0],A[0,1]+A[1,0]]
        B,_=geometry(coords[None],q)
        maxstrain=max(maxstrain,float(abs(B[0]@uv.ravel()-expected).max()))
    m=Model(0,128.,homogeneous=True)
    solution=m.solve(np.full(7,100.))
    predicted=float(m.surface(solution,[0])[0])
    exact=2*600e3*.15*(1-.35**2)/100e6*1e6
    reference=dict(predicted_center_um=predicted,closed_form_center_um=exact,relative_error=abs(predicted/exact-1),checks=solution['checks'])
    # The homogeneous plate-on-half-space displacement is independent of
    # the artificial material interfaces; here those interfaces are retained.
    result=dict(independent_shape_max_error=maxshape,independent_derivative_max_error=maxder,general_affine_strain_max_error=maxstrain,quadratic_patch=patch_test(),homogeneous_halfspace=reference)
    result['pass']=bool(max(maxshape,maxder,maxstrain)<1e-10 and reference['relative_error']<=.02 and all(reference['checks'][k]<1e-8 for k in ['free_equilibrium','vertical_reaction','external_work','energy','load_relative']))
    result['source_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),HERE/'quadratic_axisym_contact_compact.py']}
    (out/'VERIFICATION.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
    assert result['pass']

if __name__=='__main__':main()
