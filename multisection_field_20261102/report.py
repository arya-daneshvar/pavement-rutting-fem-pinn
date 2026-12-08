from pathlib import Path
import json,hashlib
import pandas as pd
H=Path(__file__).resolve().parent;R=H.parent
m=pd.read_csv(H/'baselines_001/METRICS.csv');s=pd.read_csv(H/'audit_001/SPLITS.csv')
rows=[]
for (name,role),g in m[m.target.eq('Y_mm')&m.evaluation.isin(['section_holdout','training_site_later'])].groupby(['model','evaluation']):
 rows.append(f"| {name} | {role} | {g.MAE_mm.mean():.3f} | {g.RMSE_mm.mean():.3f} | {g.RMSE_mm.min():.3f}–{g.RMSE_mm.max():.3f} |")
blockers=[dict(gate='absolute initial state/reset',evidence='audit_001/CYCLE_EVIDENCE.csv',finding='229/433 cycles lack recorded construction/open dates; assignment dates do not certify a zero residual profile, and known dates do not certify zero permanent state',needed='Defensible per-cycle state initialization from construction evidence without measured rut/profile anchors'),dict(gate='traffic and environment histories',evidence='audit_001/CYCLE_EVIDENCE.csv',finding='426/433 cycles have missing annual traffic years or unknown reset interval. Annual KESAL is an estimate/computed equivalent exposure, not axle pulse/rest forcing. AA01 richer spectra remain unqualified for units/mass/timing.',needed='Qualified units, loads/counts/time and supported reconstruction of gaps since reset; environmental mapping with its assumptions'),dict(gate='permanent constitutive law and recovery',evidence='material_002/SUMMARY.json',finding='All 24,510 cohort E-star rows are LAB_MEASURED=N; creep compliance and viscosity summaries are not a qualified irreversible tensor evolution/recovery law. Historical cyclic transfer candidates failed.',needed='Supported load/rest/temperature/state law with independently checked transfer; transparent limited assumptions cannot be renamed measured properties'),dict(gate='scalar spatial/time/domain/recovery convergence',evidence='traffic_inverse_profile_pilot_20261018/NUMERICAL_DECISION.json',finding='Historical spatial/domain gates failed; scalar mesh pass in prescribed-eigenstrain synthetic fixture does not qualify traffic-driven field trajectories; full recovery gate absent',needed='Traffic-driven unloaded residual scalar convergence on supported field cases before teacher generation'),dict(gate='FEM/PINN field evaluation',evidence='VERIFICATION.json',finding='No qualified field teachers, field PINN or valid FEM-vs-PINN prediction comparison',needed='All upstream gates before training. Do not fabricate checkpoints or scores.')]
(H/'BLOCKERS.json').write_text(json.dumps(blockers,indent=2))
prior=['scalar_fem_pinn_20261102/REPORT.md','scalar_fem_pinn_20261102/run.py','permanent_benchmark_20261008/REPORT.md','traffic_inverse_profile_pilot_20261018/NUMERICAL_DECISION.json','traffic_inverse_profile_pilot_20261018/TRAFFIC_QUALIFICATION.json','traffic_inverse_profile_pilot_20261018/CONVERGENCE.csv','fem_3d_uncalibrated_29_AA01_CN2_20261013/REPORT.md','brute_force_rutting_20261017/prepare.py','02 - First test/src/extract_ltpp.py','04 - Reproduced Literature/roadmap_20261102/stage0_001/REPORT.md','04 - Reproduced Literature/roadmap_20261102/m1a_001/REPORT.md']
(H/'PRIOR_WORK.json').write_text(json.dumps({p:hashlib.sha256((R/p).read_bytes()).hexdigest() for p in prior},indent=2))
report='''# Multi-section LTPP field experiment — 2 November 2026

**Field FEM-to-PINN experiment incomplete: necessary evidence and teacher-qualification gates are unmet.** This package adds original-database recovery, per-cycle provenance/coverage, frozen physical-section splits, empirical baseline checkpoints/predictions and independent replay. It does not substitute a synthetic experiment for field mechanics. Existing experiments, including failed results, are preserved.

## Target and cohort

1,629 accepted survey observations, 433 construction cycles, 226 physical sections. Y is max(LLH mean, RLH mean), mm; side means are retained. Every published summary label reconciles exactly. These are published station-mean summaries; this audit does not independently reproduce station averaging from all original station records or claim native/reconstructed operator equivalence. No measured rut history, measured initial profiles, or outcome/device metadata are model inputs. All cohort data have prior project exposure; these are retrospective internal evaluations, not untouched validation.

## Original evidence recovered

`audit_001/` contains fresh read-only exports of INV_AGE, EXPERIMENT_SECTION, MNT_IMP and RHB_IMP, source hashes and a per-cycle ledger. Construction/open dates occur in 204/433 cycles; 229 lack them. Assignment dates exist in all cycles, but are not certified rut resets. No date conflicts were found among the recovered per-cycle records. Calendar coverage is a necessary check only, not qualification of subannual forcing or initial state. 426 cycles have missing annual traffic years or unknown reset intervals. The seven remaining cycles are not automatically qualified. Environmental coverage is recorded separately. Recorded events occur during survey windows for 48_3739_CN4 (two) and 90_6405_CN2 (one); no outcome-selected exclusions were made for empirical controls.

The old cumulative-KESAL assembly interpolates annual traffic and falls back to first survey date if construction/opening dates are missing. Those totals were not used as qualified measured lifetime loading. Baselines retain the earlier explicitly approximated projected lifetime exposure (historical annual median × recorded age), with no assertion that it is a measured history.

`material_002/` contains freshly exported cohort material evidence: 537 asphalt creep-compliance summaries, 954 creep test summaries, 3,717 support rows, 24,510 E-star rows, 1,667 unbound records, and link-joined 1,210 viscosity inputs/242 viscosity-coefficient rows. All cohort E-star rows are marked LAB_MEASURED=N. Resilient modulus, compliance, binder viscosity and irreversible rut mobility are distinct quantities. The 2,856 referenced unique raw creep filenames were not found by a case-insensitive workspace filename search; archive/database contents were not searched by that check. No absence beyond that search scope is asserted.

`material_001/` is retained as the first extraction attempt: viscosity tables lacked direct section identifiers and initially exported zero cohort rows. `material_002/` corrects that recoverable join through ESTAR_LINK. The zero first-pass counts must not be read as absent viscosity evidence.

## Evidence classes and exclusions

- Measured/recorded source evidence: survey side summaries, dates, layer/material records, environmental station summaries and event records. A database record is not automatically a direct site measurement; source status stays attached.
- Derived evidence: identifier joins, cycle/date coverage, thickness unit conversions inherited from the prior extractor, E-star predictions marked N, climate linkage/aggregation, target maximum, section splits and errors.
- Assumptions: one-year forecast origins; historical traffic/climate windows from the earlier assembly; projected lifetime exposure; retrospective static material summaries; training-only median imputation/scaling; fixed model hyperparameters. Static source availability dates remain unqualified.
- Missing/unqualified: zero-state reset evidence, complete load/rest history, traffic spectrum semantics for the richer AA01 forcing, independently qualified permanent/recovery law and road scalar numerical qualification. Nothing missing was replaced by fabricated measurements.

No field cohort was declared mechanically eligible just because selected numeric columns were populated. `field_teacher_eligible=False` is a conservative experiment decision under the documented common blockers, not a claim that every possible local source table was exhausted. This task has not performed a fresh internet recovery.

## Frozen empirical controls

Identifier-hash split: 136 training, 45 development, 45 section holdout physical sites; all construction cycles stay together. Latest dates at repeat-survey sites are separately marked; 130 training-site latest-date observations are excluded from fitting. This is a per-site later-date test, not a single global calendar cut. Later dates at development/holdout sites are also reported as explicit subsets. Some sites have only one date and cannot enter a temporal contrast. Training rows alone fit imputation, scaling and parameters. Development observations were not used for tuning in this fixed comparator run. All four predeclared families are reported, with no post-score winner retraining.

Ridge alpha=10; ExtraTrees 300 trees/min leaf 5/max features .8; histogram boosting 200 iterations/7 leaves/learning rate .05/L2=10. Tree seeds 17,29,43; deterministic median/ridge each run once. Gradient boosting is deterministic in this configuration, so zero observed seed variation does not imply negligible model uncertainty. Separate direct models predict Y, LLH and RLH; max of predicted side heads is saved as an additional diagnostic, not substituted for direct-Y scores. No FEM or physics claim applies to these models.

| Model | Evaluation | MAE mm (seed mean) | RMSE mm (seed mean) | RMSE seed range mm |
|---|---|---:|---:|---:|
'''+ '\n'.join(rows)+'''

Held-section population: 294 observations/45 sites. Training-site later population: 130 observations/130 sites. Full side metrics, development results and temporal intersections are in METRICS.csv; SECTION_METRICS.csv gives physical-section errors; SEED_VARIABILITY.csv and LARGEST_ERRORS.csv retain variability and difficult cases. Ridge held-section LLH MAE/RMSE=2.898/3.797 mm and RLH=3.529/4.699 mm. Its later-date Y MAE/RMSE=4.315/5.818 mm shows that a lower cross-section error does not establish temporal skill. This split differs from historical experiments, so scores are not paired improvements over those studies.

## FEM and PINN disposition

Prior AA01 work uses measured initial geometry and therefore violates this task's unanchored initial-input rule. It remains diagnostic evidence only. Historical traffic-inverse pilot completed 16 trajectories/18 starts, with mesh/domain failures and no field fits. Its time-step passes do not establish scalar recovery or domain convergence. Previous material candidates failed independent cyclic stress/duration transfer. The earlier scalar fixture's synthetic prescribed eigenstrain mesh check and failed PINN seed gates remain preserved; neither supplies qualified road teachers.

No new field FEM solve or PINN training was launched. No new qualified FEM outputs, field PINN checkpoints, FEM-vs-PINN field errors or successful full experiment are claimed. BLOCKERS.json records the exact gate evidence and required resolution. Sparse source availability alone is not the only blocker: even fully populated rows lack an established traffic-to-permanent-state/recovery contract.

## Reproduction and verification

From workspace root, run `python3 multisection_field_20261102/audit.py audit_002`, `python3 multisection_field_20261102/material_audit.py material_003`, and `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 multisection_field_20261102/baselines.py baselines_002`. Each refuses an existing output directory. Baselines deliberately use frozen audit_001 splits; change an input path only under a new versioned protocol. `verify.py` replays the delivered audit_001/baselines_001 checkpoints and recomputes all saved metrics without fitting.

Verification passed source hash preservation, target reconciliation, section/cycle isolation, exclusion of temporal training outcomes, checkpoint replay (maximum difference 7.11e-15 mm) and every saved MAE/RMSE. This is computational verification, not physical validation. BASELINES.png provides the error/seed comparison; all checkpoint bundles are trusted local joblib files. Do not load untrusted bundles.
'''
(H/'REPORT.md').write_text(report)
manifest={str(p.relative_to(H)):hashlib.sha256(p.read_bytes()).hexdigest() for p in H.rglob('*') if p.is_file() and p.name!='MANIFEST.json'}
(H/'MANIFEST.json').write_text(json.dumps(manifest,indent=2))
print('Wrote report and',len(manifest),'artifact hashes')
