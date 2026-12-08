"""Assemble a reviewable completion audit only from terminal verified artifacts."""
from pathlib import Path
import json,hashlib
import pandas as pd
H=Path(__file__).resolve().parent
def main():
 v=json.loads((H/'verification_001/VERIFICATION.json').read_text())
 if not v['all_computational_checks_pass']:raise RuntimeError('Computational verification incomplete')
 c=json.loads((H/'pinn_001/COMPLETED.json').read_text());s=pd.read_csv(H/'teachers_001/STATUS.csv');p=pd.read_csv(H/'pinn_001/PREDICTIONS.csv');weak=pd.read_csv(H/'verification_001/FULL_WEAK_RESIDUALS.csv');sur=pd.read_csv(H/'pinn_001/SURROGATE_ERRORS.csv')
 q=sur.merge(weak,on=['seed','section_id','section_role'],validate='one_to_one')
 # Scalar relative tolerance uses each saved unit-forcing teacher value.
 units={sid:float(__import__('numpy').load(H/'teachers_001'/sid/'TEACHER.npz')['scalar_mm'][2]) for sid in q.section_id.unique()}
 q['scalar_pass']=[abs(e)<=max(.02,.02*abs(units[sid])) for e,sid in zip(q.scalar_unit_error_mm,q.section_id)]
 q['surface_pass']=q.surface_relative_L2<=.02;q['weak_pass']=q.normalized_free_force_L2<=.02
 q['all_diagnostic_gates_pass']=q[['scalar_pass','surface_pass','weak_pass','wire_grid_pass']].all(axis=1)
 q.to_csv(H/'evaluation_001/PINN_DIAGNOSTIC_GATES.csv',index=False)
 summary=q.groupby(['seed','section_role'])[['scalar_pass','surface_pass','weak_pass','wire_grid_pass','all_diagnostic_gates_pass']].agg(['sum','count'])
 summary.to_csv(H/'evaluation_001/PINN_GATE_SUMMARY.csv')
 audit=[('Primary Y and side targets','evaluation_001/PAIRED_PREDICTIONS.csv; source TARGETS.csv; verification_001/TEACHER_REPLAY.csv','Published max-of-side-means labels; homogeneous-slice wire mapping is conditional'),
 ('No prior rut or measured initial-profile predictors','pinn_001/SETTINGS_BEFORE_FIT.json; verification_001/INFERENCE_INPUTS.csv; infer.py','Five geometry/stiffness inputs plus assumed N/T and numerical-domain settings; no endpoint regression head'),
 ('Flat/zero-state and construction dates','PROTOCOL.md; AMENDMENT_01.md; cohort_002/ALL_ROWS.csv','Explicit assumptions at recorded dates; invalid/missing dates excluded, not recovered'),
 ('Justified traffic reconstruction','cohort_002/ELIGIBLE_ROWS.csv; sensitivity_001/ANNUAL_TRAFFIC_LEDGER.csv; sensitivity_001/METHOD.json','Pre-origin median stationary reconstruction; annual-record alternative with explicit missing/future-year reconstruction'),
 ('Published permanent-deformation law','PROTOCOL.md; fem.py','Published FHWA HMA kernel, k_z=1 spatial adaptation; no validated full tensor flow or full MEPDG claim'),
 ('Measured/derived/assumed evidence and sensitivities','evidence_001/INPUT_EVIDENCE.csv; evidence_001/PROVENANCE.json; sensitivity_001/PREDICTIONS.csv; evaluation_001/SENSITIVITY_METRICS.csv','Per-field defaults, clipping, source flags and derivations retained; initial state, date, traffic, temperature, stiffness, pressure and law coefficient assumptions tested; source material availability dates remain unqualified'),
 ('Scalar mesh/domain/timestep/unloaded-recovery gates before teachers','qualification_001; qualification_002; teachers_001/*/NUMERICS.csv; verification_001/TEACHER_REPLAY.csv','Original domain failure preserved; every promoted teacher passes per-cycle mesh/domain gates; timestep and recovery tests are exact limits of chosen model'),
 ('Frozen section split and separate later dates','cohort_002/ELIGIBLE_ROWS.csv; verification_001/VERIFICATION.json; evaluation_001/METRICS.csv','Original physical-site roles unchanged; all training-site latest-date outcomes excluded from fit'),
 ('FEM teachers and PINN checkpoints','teachers_001/*/TEACHER.npz; pinn_001/seed_17.pt; seed_29.pt; seed_43.pt','Teacher fields qualified numerically; neural approximation failures retained explicitly'),
 ('Paired baseline comparisons and error diagnostics','evaluation_001/METRICS.csv; SECTION_METRICS.csv; SEED_SUMMARY.csv; PAIRED_BOOTSTRAP.csv; COMPARISON.png','Same evaluation row IDs; existing baselines retain broader original training population'),
 ('Reproducible inference and artifact replay','reproduce.py; infer.py; verification_001/CHECKPOINT_REPLAY.csv; FEM_SOLVE_REPLAY.csv','Fresh sibling-directory rerun and all-checkpoint inference replay; independent full FEM replay on training and holdout cases'),
 ('Conditional reporting and preserved failures','evaluation_001/REPORT.md; PINN_DIAGNOSTIC_GATES.csv; qualification_001; cohort_001; teachers_001/STATUS.csv','Previously inspected internal data; no recovered initial conditions, untouched validation or validated internal mechanics claimed')]
 lines=['# Requirement-level completion audit','',
 f'Computational experiment finished with {int(s.teacher_qualified.sum())}/{len(s)} numerically qualified cycles, {p.row_id.nunique()} paired observations, and three saved neural seeds. {int(q.all_diagnostic_gates_pass.sum())}/{len(q)} seed-cycle combinations pass all declared PINN approximation diagnostics. A failed neural approximation is a negative experimental result, not a qualified forecasting surrogate.','',
 '| Requirement | Authoritative evidence | Interpretation / limits |','|---|---|---|']
 lines += ['| '+' | '.join(row)+' |' for row in audit]
 lines += ['', 'The experiment does not establish operational availability of static material inputs, recovered construction-time states, actual axle/rest histories, native-device operator equivalence for every instrument, external generalization, or validated internal stress/strain fields. Conditional numerical forecasts and empirical errors are reported with those limits.','']
 (H/'COMPLETION_AUDIT.md').write_text('\n'.join(lines))
 manifest={str(p.relative_to(H)):dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in H.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name not in ['FINAL_MANIFEST.json'] and p.suffix!='.log'}
 (H/'FINAL_MANIFEST.json').write_text(json.dumps(manifest,indent=2))
 print(json.dumps(dict(verification_pass=True,qualified_cycles=int(s.teacher_qualified.sum()),PINN_all_diagnostic_pass=int(q.all_diagnostic_gates_pass.sum()),seed_cycles=len(q),files=len(manifest)),indent=2))
if __name__=='__main__':main()
