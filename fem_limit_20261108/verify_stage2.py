"""Saved-state replay, frozen-gate audit and stage-two report."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
from quadratic_axisym_split import Model,C_matrix,NU
from compensated_residual import verify as verify_compensation
HERE=Path(__file__).resolve().parent
OUT=HERE/'recoverable_quadratic_004_split'

def main():
    protocol=json.loads((OUT/'PROTOCOL_BEFORE_RUN.json').read_text())
    ROOT=HERE.parent
    seals={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in protocol['source_sha256'].items()}
    assert all(seals.values())
    replay=[]
    for level,extent in protocol['plan']:
        tag=f'L{level}_D{extent}'
        state=np.load(OUT/f'{tag}_NODAL_STATE.npz');sample=np.load(OUT/f'{tag}.npz')
        model=Model(level,extent)
        assert np.array_equal(model.r,state['r']) and np.array_equal(model.z,state['z'])
        model.C=C_matrix(state['E_MPa']*1e6,NU)
        result=dict(u=state['u_high'],u_low=state['u_low'])
        disp,strain,stress=model.fields(result,sample['points'])
        differences={q:float(np.max(abs(v-sample[q]))) for q,v in [('displacement',disp),('strain',strain),('stress',stress)]}
        surface_error=float(np.max(abs(model.surface(result,sample['radii'])-sample['surface_um'])))
        assert max(differences.values())<1e-12 and surface_error<1e-12
        assert np.all(state['u_high'][model.fixed]==0) and np.all(state['u_low'][model.fixed]==0)
        replay.append(dict(case=tag,max_absolute_saved_field_differences=differences,surface_max_absolute_error_um=surface_error,low_to_high_displacement_norm=float(np.linalg.norm(state['u_low'])/np.linalg.norm(state['u_high'])),split_displacement_preserved=True))
    conv=pd.read_csv(OUT/'CONVERGENCE.csv')
    # Independently recompute every saved region's norm without the campaign
    # comparison helper. Frozen interface/contact regions remain included.
    for r in conv.itertuples():
        A=np.load(OUT/f'{r.coarser}.npz');B=np.load(OUT/f'{r.finer}.npz')
        if r.quantity=='surface':value=np.linalg.norm(A['surface_um']-B['surface_um'])/np.linalg.norm(B['surface_um'])
        else:
            pts=B['points'];mask=np.ones(len(pts),bool)
            if r.region=='contact_nearfield':mask=(pts[:,0]<.3)&(pts[:,1]<.5)
            elif r.region.startswith('layer_'):mask=B['layers']==7-int(r.region.split('_')[1])
            elif r.region.startswith('interface_'):mask=(abs(pts[:,1]-float(r.region.split('_')[1]))<.025)&(pts[:,0]<.6)
            w=B['weights'][mask,None];a=A[r.quantity][mask];b=B[r.quantity][mask]
            value=np.sqrt(np.sum(w*(a-b)**2)/np.sum(w*b*b))
        assert np.isclose(value,r.relative_L2,rtol=1e-10,atol=1e-12)
    required=conv[conv.comparison.str.endswith('_required')]
    assert required.relative_L2.le(.02).all()
    records=[json.loads(p.read_text()) for p in OUT.glob('L*.json')]
    algebraic=all(all(v[k]<1e-8 for k in ['free_equilibrium','vertical_reaction','external_work','energy','load_relative']) for v in records)
    assert algebraic
    independent=json.loads((HERE/'quadratic_independent_verification_001/VERIFICATION.json').read_text())
    assert independent['pass']
    verified=dict(source_seals=seals,saved_state_replay=replay,independent_norm_recomputation_pass=True,unchanged_2pct_and_1e8_gates_pass=True,compensated_arithmetic=verify_compensation(),independent_polynomial_and_homogeneous_checks_pass=True,qualified_scope='one elastic seven-layer axisymmetric reference material/load case; not 3D permanent evolution or all inversion parameters',profile_fit_calls=0,permanent_FEM_qualified=False,goal_complete=False)
    (HERE/'STAGE2_VERIFICATION.json').write_text(json.dumps(verified,indent=2))
    grouped=required.groupby(['comparison','quantity']).relative_L2.max().unstack()
    material=pd.read_csv(HERE/'material_002_status_E/SCORES.csv')
    specimen=material[material.split.eq('whole_specimen')];temperature=material[material.split.eq('within_specimen_temperature_block')]
    lines=['| comparison | displacement | strain | stress | surface |','| --- | ---: | ---: | ---: | ---: |']
    for name,row in grouped.iterrows():lines.append('| '+name+' | '+' | '.join(f'{100*row[q]:.4f}%' for q in ['displacement','strain','stress','surface'])+' |')
    report=f'''# Measured-profile FEM limit campaign — stage 2

8 November 2026. **The new quadratic recoverable-response numerical preflight passes. The full measured-profile FEM objective remains incomplete.** The user explicitly authorized earlier-profile calibration with later surveys reserved for testing. No profile calibration has yet run.

## What is now stronger

The linear Q4 refinement retained large internal-field changes and reached its 2 GiB process-memory stop at the finest case. A nine-node axisymmetric quadratic formulation now passes the same 2% mesh/domain limits in every declared common, layer, contact and interface region. The displayed entries below are the worst region for each quantity; they do not hide failing individual regions.

{chr(10).join(lines)}

Three mesh levels were executed at 128 m radius/depth. The finest was also executed at 256 m. Every solve checks applied force, constrained vertical reaction, free-DOF equilibrium, assembled/quadrature strain energy and external work with the unchanged 1e-8 limit. A homogeneous half-space check has {independent['homogeneous_halfspace']['relative_error']*100:.4f}% center-displacement error against the circular-pressure analytical solution. Independent polynomial construction, arbitrary affine strain, quadratic patch and a decimal-arithmetic residual fixture pass.

The initial quadratic campaign passed spatial comparisons but failed its force-residual limit. A wider-float attempt did not improve it because this host's `longdouble` is only 64 bits; that failed attempt is retained and labelled. Compensated sparse products plus an explicit high/low displacement representation then resolved cancellation in the large-domain linear solve. Both displacement components are saved; field queries evaluate their separate contributions before summing. The original sources and failed verdicts were not modified. The largest process stayed below the declared 2 GiB sampled RSS cap. Replay reproduces saved raw displacement, strain, stress and surface samples, and independent norm calculations reproduce all gates.

The reference uses the historical 2018 laboratory-interpolated elastic moduli and recorded seven-layer geometry. Granular/subgrade modulus, Poisson ratios and static FWD interpretation remain assumptions. A pass for this reference does not cover every stiffness candidate, actual FWD pulse duration, constitutive evolution, 3D truck contact or irreversible deformation. No field inversion is enabled by the numerical campaign itself.

## Material-quality correction

Stage 1 included all 108 linked test records as an exploratory screen. The successor requires status E in the data, link and master rows and excludes three incomplete-QC layer-4 records. All 105 eligible rows are retained. The surface-layer whole-specimen screen still passes {int(specimen.screening_pass.sum())}/{len(specimen)} tests. Temperature-block tests pass only {int(temperature.screening_pass.sum())}/{len(temperature)}; layer 4's high-temperature block has only one eligible frequency. The material model remains an admissible recoverable-response candidate, with unqualified extrapolation and unidentifiable spectrum tails; it is not a measured permanent-strain law. Stage 1 results and exclusions are preserved.

## Route to the measured profile

The next available actions are to qualify recoverable numerical response across the intended stiffness envelope, use quality-controlled FWD measurements to constrain effective elastic parameters and uncertainty, and recover/validate the native laser observation and traffic contracts. Earlier measured profiles can then constrain an explicitly stated permanent/reconstruction model once its applicable numerical gates pass; later visits must remain evaluation-only. Historical later-survey exposure is disclosed, so this will be a procedural retrospective holdout rather than newly blind validation.

The measured native-coordinate full transverse profile remains the target. A scalar rut endpoint, a compliant elastic column, or this FWD prerequisite cannot substitute for the requested FEM. Repeat survey registration, irreversible mixture behavior, pulse/rest forcing and internal initial state remain unresolved. They must be represented as assumptions/uncertainty or recovered evidence, never fabricated measurements. New profile-fit calls: 0. New permanent-deformation teachers: 0. PINN training: 0.

Authoritative outputs: `recoverable_quadratic_004_split/`, `STAGE2_VERIFICATION.json`, `material_002_status_E/` and `CALIBRATION_SCOPE.json`. Earlier numerical attempts remain diagnostic or failed. `REPORT.md` retains the first-stage evidence ledger; this report supersedes its pending-calibration statement.
'''
    (HERE/'STAGE2_REPORT.md').write_text(report)
    print(json.dumps(dict(passed=True,scope=verified['qualified_scope'],goal_complete=False),indent=2))

if __name__=='__main__':main()
