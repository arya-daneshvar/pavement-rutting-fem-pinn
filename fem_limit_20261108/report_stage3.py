"""Audit terminal stiffness-envelope results without promoting a rutting model."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
OUT=HERE/'stiffness_envelope_008_graded'

def main():
    decision=json.loads((OUT/'DECISION.json').read_text())
    protocol=json.loads((OUT/'PROTOCOL_BEFORE_RUN.json').read_text())
    unchanged={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in protocol['source_sha256'].items()}
    assert all(unchanged.values())
    conv=pd.read_csv(OUT/'CONVERGENCE.csv')
    for row in conv.itertuples():
        A=np.load(OUT/f'{row.coarser}.npz');B=np.load(OUT/f'{row.finer}.npz')
        if row.quantity=='surface':v=np.linalg.norm(A['surface_um']-B['surface_um'])/np.linalg.norm(B['surface_um'])
        else:
            pts=B['points'];mask=np.ones(len(pts),bool)
            if row.region=='contact':mask=(pts[:,0]<.3)&(pts[:,1]<.5)
            elif row.region.startswith('layer_'):mask=B['layers']==7-int(row.region.split('_')[1])
            elif row.region.startswith('interface_'):mask=(abs(pts[:,1]-float(row.region.split('_')[1]))<.025)&(pts[:,0]<.6)
            w=B['weights'][mask,None];a=A[row.quantity][mask];b=B[row.quantity][mask]
            v=np.sqrt(np.sum(w*(a-b)**2)/np.sum(w*b*b))
        assert np.isclose(v,row.relative_L2,rtol=1e-10,atol=1e-12)
    records=[json.loads(p.read_text()) for p in OUT.glob('B*_L*_D*.json')]
    algebraic=all(all(r[k]<1e-8 for k in ['free_equilibrium','vertical_reaction','external_work','energy','load_relative']) for r in records)
    spatial=conv.relative_L2.le(.02).all()
    broad=len(records)==12 and len(decision.get('corners',[]))==4 and algebraic and spatial
    assert broad==decision['passed']
    independent=json.loads((HERE/'quadratic_independent_verification_004_graded/VERIFICATION.json').read_text())
    assert independent['pass']
    grouped=conv.groupby(['comparison','quantity']).relative_L2.max().unstack()
    lines=['| test | displacement | strain | stress | surface |','| --- | ---: | ---: | ---: | ---: |']
    for name,r in grouped.iterrows():lines.append('| '+name+' | '+' | '.join(f'{100*r[q]:.4f}%' for q in ['displacement','strain','stress','surface'])+' |')
    verification=dict(source_seals=unchanged,norms_independently_recomputed=True,completed_numerical_cases=len(records),full_corner_envelope_pass=bool(broad),independent_polynomial_and_homogeneous_pass=True,qualification_scope='2018 fixed-AC effective-stiffness bounds corners, not every interior point or irreversible FEM',profile_fits=0,goal_complete=False)
    (HERE/'STAGE3_VERIFICATION.json').write_text(json.dumps(verification,indent=2))
    status='passes' if broad else 'does not pass'
    text=f'''# Measured-profile FEM limit campaign — stage 3

8 November 2026. The prior turn was progress: it established and replayed a numerically qualified nominal recoverable-response reference. This turn extends qualification to the declared effective-stiffness envelope and rebuilds measured FWD inputs. **The full measured-profile/permanent-FEM goal remains incomplete.**

## Executed stiffness-envelope qualification

The latest campaign {status}. {len(records)} cases completed. Four requested corners are granular/subgrade effective moduli of 20/10, 1000/500, 20/500 and 1000/10 MPa, with fixed 2018 laboratory AC moduli and recorded interfaces. At each corner, Q9 levels 1/2 are compared at radius/depth 256 m, and level 2 is compared at 128/256 m. Each declared layer, interface, contact and common-volume field is retained. The same 2% field limits and 1e-8 force/reaction/work/energy limits apply.

{chr(10).join(lines)}

The assembled-matrix equilibrium calculation suffered cancellation in the soft-soil case. The successor evaluates the finite-element variational residual directly from compensated element strain/stress and an explicit two-component displacement. Element strain is evaluated from local vertical displacement differences, annihilating a rigid translation before multiplication. Per-element vertical force balance is an exact FE partition-of-unity identity. The sparse matrix is retained as a preconditioner; its residual is reported separately rather than hidden or called the new physical residual. Decimal arithmetic, independent shape/derivative construction, affine/quadratic patch tests and the homogeneous half-space reference support the numerical implementation, not field material truth.

A stiff-soil corner revealed a real 2.59% upper-layer strain change near the plate edge. Geometrically refined plate-edge and upper-layer cells now halve their local spacing between levels. A graded subgrade replaces expensive uniform deep cells. The resource protocol changed only after failed memory/swap stops were recorded: sequential children have a 3 GiB RSS cap, 128 MiB swap-growth stop and 180 s per case. The host reported 8 GiB physical memory and 58% free memory before that amendment. Numerical tolerances were never relaxed. Failed campaigns 001–007 remain preserved.

## Measured FWD inputs and next identification step

The 2018 inputs were independently rebuilt from the prepared drop source: 44 status-E drops at 11 stations, nine measured sensors, and a recorded 150 mm plate radius. Pressure normalization to 600 kPa retains DROP_LOAD as pressure, not total force. Six fixed even-index stations calibrate; five odd-index stations are spatial evaluation. Rebuilt basins and 2018 status-E laboratory interpolation reproduce the archived values. Within-station repeat residuals supply the empirical perturbations; no noise floor is fabricated.

The 2020 layer-4 temperature is unsupported by qualified 10 Hz tests; a neighboring frequency or fitted temperature extrapolation is not substituted. The 2022 FWD values and later rut elevations were not loaded by this input rebuild. Layer 5 modulus interpolation, Poisson ratios and the quasi-static 10 Hz interpretation remain assumptions. Laboratory test dates are retrospective, not operationally available in 2018.

`run_fwd_inverse.py` implements a bounded, gated two-parameter conventional inverse with synthetic multi-start recovery and empirical-repeat perturbation tests before any field fit. It is not promoted merely because the script exists. Only executed outputs can establish identification or accuracy. Each fitted candidate still needs an independent fine-mesh check, model-discrepancy assessment and sensitivity to the fixed material/forcing assumptions. Recoverable FWD stiffness does not identify permanent mobility.

## Additional LTPP evidence

Source metadata confirm laser visits in 2023 and 2024, each with 499 station profiles. They are reserved as possible later-date evaluation; their elevations have not been loaded into this campaign. The local SQL profile backup exists, but the Docker daemon was unavailable during the read-only check, so no restore or new export is claimed. Repeat physical registration, raw processing/control metadata and complete traffic pulse/rest forcing remain unresolved.

The target is still the complete signed transverse profile, with earlier profiles permitted for calibration and later visits reserved for testing. This axisymmetric FWD work is a prerequisite for material constraints and cannot replace a transverse/3D permanent-deformation FEM. No new profile fits, permanent teachers or PINN training were executed in this stage. `STAGE3_VERIFICATION.json` and the latest campaign's `DECISION.json` are authoritative for the narrow qualification described here.
'''
    (HERE/'STAGE3_REPORT.md').write_text(text)
    print(json.dumps(verification,indent=2))

if __name__=='__main__':main()
