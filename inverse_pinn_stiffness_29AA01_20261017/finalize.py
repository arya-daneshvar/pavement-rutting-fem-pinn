"""Report retained negative gates without promoting an inverse result."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/rutting-inverse-matplotlib')
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

P=Path(__file__).resolve().parent
def main():
    numerical=json.loads((P/'NUMERICAL_DECISION.json').read_text())
    material=json.loads((P/'MATERIAL_QUALIFICATION.json').read_text())
    verify=json.loads((P/'VERIFICATION.json').read_text())
    assert verify['verification_pass'] and not numerical['pass_gate'] and not material['pass_all_calibration_dates']
    d=pd.read_csv(P/'CONVERGENCE.csv');rows=[]
    labels=['Surface deflection','Internal displacement','Internal strain','Internal stress']
    for comparison in ['mesh_medium_fine','domain_32_64']:
        values=[]
        for quantity in ['surface','displacement','strain','stress']:
            a=d[(d.comparison==comparison)&(d.quantity==quantity)&(d.region.isin(['sensors_and_contact','all_common_nearfield']))]
            values.append(100*a.relative_L2.iloc[0])
        rows.append(values)
    fig,axes=plt.subplots(1,2,figsize=(11,4.9),sharex=True)
    for ax,values,title in zip(axes,rows,['Mesh refinement: medium to fine','Domain extension: 32 m to 64 m']):
        y=np.arange(4);ax.barh(y,values,color=['#278568' if v<=2 else '#b64c40' for v in values]);ax.set_yticks(y,labels);ax.invert_yaxis()
        ax.axvline(2,color='#283c50',linestyle='--',label='Fixed 2% gate');ax.set_xlim(0,19);ax.set_xlabel('Relative field difference (%)');ax.set_title(title,fontsize=11)
        for yy,v in zip(y,values):ax.text(v+.25,yy,f'{v:.2f}%',va='center',fontsize=10)
        ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
    fig.suptitle('29-AA01 CN2: numerical qualification failed',fontsize=15,fontweight='bold')
    fig.text(.5,.035,'Surface convergence alone does not qualify internal fields. No inverse fit or PINN training performed.',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.08,1,.92));fig.savefig(P/'QUALIFICATION.png',dpi=180);plt.close(fig)
    decision=dict(status='stopped_at_preconditions',bounded_preflight_completed=True,inverse_pinn_test_completed=False,numerical_gate_pass=False,material_gate_all_dates_pass=False,synthetic_parameter_recovery_run=False,parameter_identifiability_established=False,conventional_field_fit_run=False,PINN_training_run=False,evaluation_2022_scored=False,recovered_material_parameters=None,improved_FEM_demonstrated=False,verification_pass=verify['verification_pass'],stop_reason=['Internal mesh convergence failed the fixed 2% gate','Internal displacement domain convergence failed the fixed 2% gate','2020 layer4 temperature exceeds status-E interpolation support at10Hz'],interpretation='This preflight does not establish whether inverse PINNs improve LTPP-calibrated FEMs. No identifiable parameters or improved FEM is claimed.')
    (P/'DECISION.json').write_text(json.dumps(decision,indent=2)+'\n')
    text='''# Inverse PINN stiffness experiment: 29-AA01 CN2

17 October 2026. **The bounded prerequisite tests completed, but the inverse-PINN comparison did not proceed.** Fresh numerical qualification failed, and the 2020 calibration temperature lacks qualified laboratory support for one asphalt layer. No stiffness parameters were fitted, no PINN was trained, and no improved FEM has been demonstrated. The proposed inverse method remains untested by this run.

## Frozen scope and data

The experiment isolates recoverable FWD response in a flat, seven-layer, axisymmetric, perfectly bonded, isotropic, quasi-static model. It is a new local numerical problem; it does not repair or replace any earlier 3D or Vermont result. Thicknesses are Missouri section representatives. Stress/strain and the global equilibrium operator use SI units, engineering shear, and downward-positive depth. A uniform 600 kPa pressure acts on the measured 150 mm circular plate. It is a pressure-normalization reference, not an invented observed drop. Raw load histories and dynamic inertia are unavailable.

2018-04-24 and 2020-06-23 are the calibration dates; lane F1, drop height 2, status-E drops with eligible joined metadata are selected. Six even-index stations are allocated to calibration (48 drops), with five alternating stations reserved for spatial evaluation (40 drops). Signed sensor offsets, including the negative-offset ninth sensor at the same absolute radius as another sensor, are preserved. The 2022-11-14 date remains evaluation-only; its observations were not used for parameter/model selection or scored. Historical 2022 data had been inspected in previous work, so this is not a newly blind test.

FIELD_SET=1 asphalt specimens constrain layers 7, 6, 4 and 3 through interpolation of log storage modulus in temperature and log frequency. The initial 10 Hz effective-elastic approximation is an assumption, not an identified FWD loading frequency or a fitted viscoelastic law. Layer 5 uses an explicitly assumed geometric mean of layers 6 and 4. Poisson ratios are assumptions. Granular and subgrade 100/80 MPa values are the declared baseline, not estimates. Candidate bounds and the two-parameter/subgrade-only synthetic recovery plan are retained in PROTOCOL.json. Neither candidate plan was executed after the prerequisites failed.

The section probe temperature profile supplies a median for each training date, interpolated to layer middepths; endpoint continuation is assumed. These probes do not measure temperature at every FWD station. Laboratory test and sampling dates make this retrospective evidence.

## Material gate

The full laboratory extract contains 108 rows: 105 status E and three status C. All three C rows are layer 4 at 45.2 C and 1, 10, or 25 Hz. The status-E 10 Hz layer-4 measurements extend only to 19.9 C. The mapped representative layer-4 temperature is about 15.00 C in 2018 (supported), but 26.76 C in 2020 (unsupported).

The first preparation attempt stopped before any FEM solve when interpolation encountered this support gap. Its code, log and seals are preserved under attempt_001/. The next preparation pass records the gap explicitly and permits only the independent supported 2018 numerical check. No C row was promoted and no laboratory extrapolation was performed. Other frequencies were not searched for a favorable field outcome.

LTPP status C does not establish that a value is false; it records incomplete QC progression and can indicate an unpassed range check. The actual cause for these three rows is unresolved. They cannot silently supply the same evidence status as E data. See [FHWA QC definitions](https://www.fhwa.dot.gov/publications/research/infrastructure/pavements/ltpp/15049/010.cfm).

## Numerical gate

The new vectorized Q4 implementation reuses only the historical layer/mesh type definitions for independent verification. Its physical-coordinate derivative uses the inverse Jacobian transpose. Element affine and rigid-motion checks, finite-difference physical derivatives on a skew element, and an independent element-by-element assembly on an identical rectangular mesh were checked. Raw element displacement derivatives supply strain and constitutive stress; there is no smoothing or stress recovery.

Five seven-layer cases cover three meshes and 16/32/64 m domain radius/depth. A sixth homogeneous half-space case checks the analytical circular-load center deflection. All five layered cases passed the 1e-8 equilibrium, reaction, energy and force checks. The homogeneous analytical center error was **0.083%**, below the fixed 2% criterion. The largest layered case contains 39,468 Q4 elements and 79,776 displacement DOFs. Small algebraic residuals do not establish discretization convergence.

The following changes compare the two finest meshes and the two largest domains:

| Comparison | Surface deflection | Common-field displacement | Common-field strain | Common-field stress |
|---|---:|---:|---:|---:|
'''
    for title,values in zip(['Medium → fine mesh','32 → 64 m domain'],rows):text+='| '+title+' | '+' | '.join(f'{v:.3f}%' for v in values)+' |\n'
    text+='''
The same 2% threshold applies throughout. Mesh strain/stress and domain displacement fail. The worst layer-specific mesh change is 52.01% for layer-4 strain. Contact and interface neighborhoods also contain failed stress/strain checks; CONVERGENCE.csv retains every result, including the coarser-mesh and smaller-domain failures.

Common physical evaluation points cover radius 0–4 m and depth 0–4 m. They use fixed volume weights and containing-element gradients. Per-layer comparisons include the entire sampled near-field region; contact neighborhoods use radius <0.3 m and depth <0.5 m, and interface bands use the saved declared depth neighborhoods. These are finite sampled numerical diagnostics, not a proof of convergence everywhere. The subgrade-depth grid near the load is preserved during domain extension. The graded far mesh and layer refinement change between resolution levels, and their contribution to the failed internal norms is not separately identified here.

The field-valued 2% convergence requirement is intentionally stricter than an FWD sensor-only surrogate requirement: this experiment aimed to support better FEMs and eventually internal mechanics. A surface-only inverse calibration could be a different research objective, but was not substituted after seeing these failures. No instrument accuracy or measurement-error floor is inferred from the numerical threshold.

## Disposition and next justified work

The frozen rule stops escalation at an unmet numerical/material prerequisite. The saved reference fields are **unqualified diagnostic outputs**, not physical labels. Parameter recovery, identifiability, neural optimization, field calibration, and held-out accuracy remain unestablished. No conclusion that inverse PINNs are impossible follows from this preflight.

A successor needs an internal-field convergence repair (including near-interface and far-field interpolation resolution) and boundary/domain qualification under the unchanged gates. Separately, the 2020 layer-4 support gap requires documented QC resolution or a scientifically specified constitutive treatment with independent validation. Restricting an experiment to supported 2018 conditions would change temporal scope and must be declared explicitly; it would not validate 2020/2022 transfer. These are technical next steps, not improvements demonstrated by this run.

## Files and verification

- PROTOCOL.json and INPUT_MANIFEST.json: fixed choices and source hashes.
- SELECTED_BASINS.csv / CALIBRATION_DATE_SELECTION.csv / DATA_SPLIT.json: station allocation and normalized repeats.
- MATERIAL_QUALIFICATION.json / TEMPERATURE_MAPPING.json / LAB_INTERPOLATION.csv: measurement support and assumptions.
- NUMERICAL_CASES.json / CONVERGENCE.csv / NUMERICAL_DECISION.json: all six numerical cases and unchanged thresholds.
- ELEMENT_CHECKS.json / HOMOGENEOUS_CHECK.json / VERIFICATION.json: analytic, derivative, independent assembly and source-preservation checks.
- REFERENCE_FIELDS.npz: diagnostic seven-layer displacement, strain and stress; not qualified for supervision.
- QUALIFICATION.png / DECISION.json: concise visual and machine-readable disposition.
- REPRODUCE.md: isolated replay instructions. attempt_001/ preserves the initial support failure.

Verification passed: independent assembly agreement, physical derivatives, input hashes, station disjointness, calibration-date filtering and numerical-failure replay. Source hashes for every listed scientific input are unchanged. Preservation is claimed for those hashed inputs; no before-state manifest was taken of the entire workspace. All prior scientific outputs were left in place.
'''
    (P/'REPORT.md').write_text(text)
    manifest={str(f.relative_to(P)):hashlib.sha256(f.read_bytes()).hexdigest() for f in P.rglob('*') if f.is_file() and '__pycache__' not in str(f) and f.name!='OUTPUT_SHA256.json'}
    (P/'OUTPUT_SHA256.json').write_text(json.dumps(manifest,indent=2)+'\n')

if __name__=='__main__':main()
