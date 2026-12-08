"""Render evidence-backed Markdown reports from saved audit results."""
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd
BASE=Path(__file__).resolve().parent
OUT=BASE/'outputs'
ROOT=BASE.parent
m=json.loads((OUT/'measurement_summary.json').read_text())
e=pd.read_csv(OUT/'development_eligibility.csv')
r=pd.read_csv(OUT/'forecast_rows.csv')
p=r[(r.task=='next_visit')&(r.track=='anchor_only')]
b=pd.read_csv(OUT/'baseline_metrics.csv')
ci=pd.read_csv(OUT/'section_bootstrap_intervals.csv')
manifest=json.loads((OUT/'run_manifest.json').read_text())

def table(d): return d.to_markdown(index=False,floatfmt='.4f')

rows=[]
for device,g in e.groupby('device_codes'):
 rows.append(dict(device=device,sections=len(g),same_exact_station_set_sections=int(g.same_station_set.sum()),median_horizon_days=g.horizon_days.median(),median_abs_progression_mm=g.progression_mm.abs().median(),median_station_sampling_difference_SE_mm=g.sampling_difference_se_mm.median(),apparent_decreases=int(g.progression_mm.lt(0).sum())))
cohorts=pd.DataFrame(rows)
cohorts.to_csv(OUT/'measurement_cohort_horizon_summary.csv',index=False)
long=r[(r.task=='at_least_730_days')&(r.track=='anchor_only')]
near=pd.read_csv(OUT/'observed_progression_audit.csv').query('days <= 30')
near.to_csv(OUT/'near_date_diagnostic.csv',index=False)
origin=r[(r.task=='next_visit')&(r.track=='origin_proxy')]
primary_se_ratio=(e.progression_mm.abs()/e.sampling_difference_se_mm)
# Verify deterministic target reconstruction against source-archive visit means.
v=pd.read_csv(OUT/'original_visit_audit.csv').rename(columns={'SURVEY_DATE':'target_date'})
check=p.merge(v[['section_id','target_date','wire_mm']],on=['section_id','target_date'],validate='one_to_one')
max_roundtrip=float((check.target_mm-check.wire_mm).abs().max())
check[['section_id','target_date','target_mm','wire_mm']].to_csv(OUT/'scored_target_original_roundtrip.csv',index=False)
audit=f'''# Measurement audit — 7 October 2026

Decision: the extracted data support a transparent **development baseline comparison**, but do not yet establish reliable physical progression or a repeatability-based practical acceptance threshold. Keep the observed wire endpoint; do not impose monotonicity on scored observations or delete difficult sections. No additional FEM or large training is justified by this measurement evidence alone.

## Reconstruction and source coverage

Four existing original-point extraction archives contain {m['n_source_points']:,} point rows and {m['n_unique_station_profiles']:,} unique station profiles, covering {m['n_visits']} visits and {m['n_sections']} construction-cycle section IDs. The broader archive audit includes already extracted development and previously inspected candidate/confirmation evidence; it is not a new reserved cohort. These are local processed extracts of original database profiles; no database was restored or reread. Source paths/hashes are in `outputs/run_manifest.json`.

No duplicate transverse offsets were found within extracted station profiles. {m['source_copy_station_profiles']} unique profiles occur in overlapping archives; all checked scalar reconstructions agree within 1e-8 mm. These archive copies are not survey repeats. Recorded index station matching deltas are zero. In one precheck source 26 points fail the width gate; they remain visible in the audit. No primary three-visit section fails its inherited usability/width gate.

Positive-up elevation and mm/m conventions are independently exercised by analytic tests. Source LLH/RLH names require the explicit swap documented in the task specification. Among usable included stations, absolute wire-depth differences from published station indices have 95th percentile {m['wire_delta_abs_p95_mm']:.4f} mm and maximum {m['wire_delta_abs_max_mm']:.4f} mm. All {m['published_summary_matched_visits']} reconstructed visits join to published ANALYSIS_RUTTING summaries; reconstructed maximum-mean differences have 95th percentile {m['published_visit_delta_abs_p95_mm']:.4f} mm and maximum {m['published_visit_delta_abs_max_mm']:.4f} mm. The maximum difference between the mean of published integer station depths and the integer visit summary is {m['index_mean_vs_analysis_abs_max_mm']:.4f} mm. These bounded differences are consistent with the existing reconstruction/quantization policy; they do not establish survey repeatability. Original-vs-scored primary target reconstruction agrees within {max_roundtrip:.3g} mm.

## Repeatability, decreases and sampling

There are {m['n_same_date_repeat_pairs']} distinct same-date visit/run pairs in these deduplicated extracts. True repeat-measurement variability therefore cannot be estimated here. There are {len(near)} near-date pairs at 12–28 days, with changes between {near.delta_mm.min():.3f} and {near.delta_mm.max():.3f} mm; permanent change during that interval and environmental/device effects are not controlled. They are a descriptive diagnostic, not a repeatability sample. Raw SQL/backups may contain other repeats that these extracts do not expose.

Across {m['adjacent_pairs']} within-cycle adjacent dates, {m['decrease_fraction']:.1%} decrease and median absolute change is {m['median_abs_progression_mm']:.3f} mm. {m['changed_width_pairs']} change width regime and {m['changed_station_set_pairs']} change their exact station set. No device change appears inside these extraction subsets; this does not establish that the full section histories are single-device. Every pair and geometry flag is retained in `outputs/observed_progression_audit.csv`.

For the primary next-visit cohort, {int(e.progression_mm.lt(0).sum())}/17 decrease; median absolute progression is {e.progression_mm.abs().median():.3f} mm over a median {e.horizon_days.median():.0f} days (range {e.horizon_days.min():.0f}–{e.horizon_days.max():.0f}). Median magnitude divided by the quadrature sum of station jackknife SEs is {primary_se_ratio.median():.3f}; {int(primary_se_ratio.lt(1).sum())}/17 changes are smaller than that spatial-sampling proxy. This ratio is not a test of genuine change: adjacent errors may be correlated and systematic survey error is absent from the denominator. Station jackknife SE measures spatial heterogeneity and sampling variability, not instrument repeatability.

{table(cohorts)}

The D-device cohort has consistent exact station locations and is preferable for an initial profile-based alignment check, but four sections cannot support a strong transfer claim. P-device survey station locations change in all 13 primary sequences; the observed visit mean remains the primary endpoint, with sampling variability explicitly acknowledged. Do not exclude these sections because their scores or progression are difficult. A common-station endpoint would change the estimand and is not substituted here.

The prespecified ≥730-day diagnostic has {len(long)} sections, median horizon {long.horizon_years.median()*365.25:.0f} days and median absolute progression {(long.target_mm-long.anchor_mm).abs().median():.3f} mm. It offers a larger apparent signal but no independent repeatability calibration. Its learned baseline still does not beat persistence. Neither horizon is certified as a physically identifiable progression task from this audit.

## Construction and intervention evidence

All 17 frozen primary sequences stay in one construction-cycle ID and inherit zero recorded maintenance/rehabilitation events inside their selection windows from the section registry. Their state/SHRP physical section identities are unique, so no other cycle from the same physical section enters an outer-training fold. The broader audit computes progression only within construction cycles. The joined published-summary table retains construction/open-to-traffic dates for inspection. No independent reread of raw maintenance tables or event-publication chronology was performed; absent registry events must not be equated with proof of no intervention. The old cohort-selection rules remain historical, retrospective selection, not a prospective eligibility audit.

## Observation-error model decision

Fixed smoothed persistence uses 0.75 H2 + 0.25 H1 and permits increases or decreases. Additional two-anchor weighted-isotonic persistence is evaluated separately with 0.5/1/2 mm floors using only known anchor jackknife SEs. These are transparent assumption-sensitivity baselines. No latent-state likelihood is claimed calibrated. An eventual monotonic physical state requires a separate observation-error likelihood with device, station-sampling and survey systematic terms fitted on training-fold repeats only; its assumptions must be tested without replacing the raw target.

Next evidence gate: recover independently identified repeat profiles/runs or obtain a documented device-specific repeatability study linked to the measurement operator; audit survey registration and intervention dates. Freeze the practical mm threshold only after that evidence. No guarantee of improved learning follows from longer horizons alone.
'''
(BASE/'MEASUREMENT_AUDIT.md').write_text(audit)
keep=['model','progression_R2','absolute_R2','MAE_mm','RMSE_mm','bias_mm','n_sections']
primary=b[(b.task=='next_visit')&(b.track=='anchor_only')&~b.model.str.startswith('isotonic')]
extra=b[(b.task=='next_visit')&(b.model=='compact_data_only')][['track',*keep]]
long_metrics=b[(b.task=='at_least_730_days')&(b.track=='anchor_only')&~b.model.str.startswith('isotonic')]
gain=ci[(ci.task=='next_visit')&(ci.track=='anchor_only')&(ci.model=='compact_data_only')&(ci.quantity=='RMSE_gain_vs_smoothed_persistence')].iloc[0]
smoothgain=ci[(ci.task=='next_visit')&(ci.track=='anchor_only')&(ci.model=='smoothed_persistence')&(ci.quantity=='RMSE_gain_vs_raw_persistence')].iloc[0]
registry=pd.read_csv(OUT/'fold_registry.csv')
isotonic=b[(b.task=='next_visit')&(b.track=='anchor_only')&b.model.str.startswith('isotonic')][keep]
report=f'''# Rutting forecast status — 7 October 2026

**Decision: do not launch substantial training or additional FEM generation.** The requested phases 1–3 and existing-evidence portion of phase 4 have been completed as a bounded local audit and inexpensive baseline screen. Task and evaluation rules are frozen; measurement reliability and physical-teacher validity remain failed/unresolved gates. No successful progression model or validated internal-state inference is claimed.

## Preserved benchmark and new task

The corrected historical confirmation remains 23 sections/23 targets: equilibrium progression R² −0.504820, no-PDE/FEM-supervised −0.361513, raw persistence −0.098544 and latent persistence −0.053683. It has been inspected and is never an untouched test again. All {manifest['historical_files_preserved']} files under its evaluation directory were hashed before this pass and verified unchanged afterward (`outputs/historical_failure_freeze.json`). The initial 18-section run and other prior outputs were not edited. The required September reports were read, including the one-seed 17-section/28-target mechanics screen; its selected systems have no demonstrated persistence advantage and are not promoted.

The new primary task uses the same existing 17 development sections, two measured anchors and only the next visit (17 targets), with no held-out adaptation or FEM. It is a different horizon restriction from the historical 28-target mechanics screen, not a directly comparable improved score. No new uninspected cohort was verified or scored. Cold start is deferred.

## Measurement decision

The audit covers {m['n_visits']} visits/{m['n_sections']} construction-cycle IDs, joins every visit to published rut summaries, checks signs/units, source duplication, station indexing, widths and within-cycle chronology, and records inherited intervention eligibility. Approximately {m['decrease_fraction']:.1%} of adjacent visits decrease. No same-date repeat pairs exist in these extracts; repeatability is unquantified. P-device longitudinal station sampling changes throughout the primary cohort. A practical mm acceptance threshold is therefore not defensibly set. Full evidence and limitations are in `MEASUREMENT_AUDIT.md`.

## Strict baseline results

Development LOSO, with fitted preprocessing and ridge selection fully refitted inside training/inner folds. No outer section rows enter model fitting or tuning. Identical raw observed targets, H1/H2 anchors and supplied date horizons are used within each comparison. Ordinary progression R² always subtracts raw H2, including when the predictor uses a smoothed anchor. The trend selects zero slope trust in every primary outer fold and hence equals raw persistence.

{table(primary[keep])}

The compact model's paired RMSE gain versus smoothed persistence has a 95% section-bootstrap interval [{gain.low_95:.3f}, {gain.high_95:.3f}] mm (positive means improvement). Smoothed-minus-raw persistence gain is [{smoothgain.low_95:.3f}, {smoothgain.high_95:.3f}] mm. Neither supports promotion of a learned forecast. High absolute R² here chiefly reflects the measured anchor. Section error/uncertainty tables and all 2,000-replicate intervals are retained, including negative R² and every eligible section. Single-target section R² is undefined; section MAE/RMSE/bias are provided.

Origin and conditional covariates are separated:

{table(extra)}

The anchor-only track has availability-safe features for the supplied query date. Origin-proxy historical exposures enforce YEAR ≤ origin year − 2, but lack publication vintages; structure dates are also unverified. Therefore these are proxy scenario results, not operational availability certification. {int(origin.traffic_latest_source_year.isna().sum())}/17 lack a historical traffic proxy and {int(origin.climate_latest_source_year.isna().sum())}/17 lack a historical climate proxy; imputation is fitted only on training folds. Conditional results use subsequently recorded interval exposure. The existing builder's `expected` traffic and `climate_history` wording does not make these future records available at origin.

Predetermined longer-horizon diagnostic, first existing visit ≥730 days after H2:

{table(long_metrics[keep])}

This changes cohort and horizon and is reported separately. Its results do not justify substantial training.

Observation-model sensitivity, raw measured targets unchanged:

{table(isotonic)}

These fixed-floor isotonic assumptions are not validated survey-error models; no floor is selected as a new final model based on these outer scores.

## Physical teacher and next prototype

Existing revalidation classifies the forward FEM as suitable only for weak aggregate constraints; some permanent-strain aggregates and recovered interface fields are mesh-unstable. Independent DLR supports bounded recoverable extrema, not layerwise permanent deformation. The later two-layer interface study improves force/interface consistency but still fails field accuracy and seed gates. Unknown material/permanent parameters and inferred states remain uncertain.

The current measured-profile loss can flow solely through a discrepancy head and scalar endpoint ridge. It does not establish residual displacement-to-profile coupling. The smallest justified successor is a compact homogeneous/two-layer displacement model with strain/stress relationships imposed directly, independent balance/interface/field verification, then a homogeneous cyclic load/unload permanent-strain benchmark. No three-layer or LTPP campaign starts before those gates pass. The contract and numerical acceptance gates are in `FEM_EVIDENCE_AND_PROTOTYPE.md`; practical mm gates remain blocked by measurement evidence.

## Reproducibility and inference

Run `python3 -m forecast_audit_20261007.run` and `python3 -m forecast_audit_20261007.report` from the project root. `config.json` was saved before scoring. Run the six focused invariant tests with `python3 -m unittest forecast_audit_20261007.test_pipeline -v`; all passed. Requirements are Python, NumPy, pandas, PyArrow, scikit-learn, and tabulate for Markdown rendering; exact installed versions are in `outputs/environment_versions.json`. No neural training, FEM execution, data acquisition, or external messaging occurred.

The pass took {manifest['runtime_seconds']:.1f} seconds excluding reporting. All 17 held-out compact-baseline fold bundles replayed in clean subprocesses with FEM/neural imports forbidden and only whitelisted feature payloads; maximum difference was {manifest['clean_FEM_disabled_fold_replay_max_delta_mm']:.3g} mm. Future-outcome columns are rejected. The standalone `infer.py` needs only NumPy/JSON and never imports the teacher. `outputs/inference_bundle.json` is a complete full-development **data-only baseline** bundle, not a mechanically coupled model; its training-set replay is not used as an evaluation result. All out-of-section bundles, predictions, registry and evidence hashes are saved.

| Claim | Current status |
|---|---|
| LTPP progression accuracy superior to strong baselines | Not supported |
| Mechanically coupled primary wire-rut prediction | Not implemented/verified by historical endpoint path |
| Internal-state physical validation | Not supported |
| Historical and new baseline inference without FEM | Supported for documented inputs/replay |
| Verified forecast-origin traffic/climate availability | Anchor-only supported; exposure proxies not publication-verified; interval track conditional |
| Locked independent final confirmation | Not performed; no verified uninspected cohort |

The next work is to resolve survey repeatability/registration and repair the failed compact layered mechanics gate. Existing failed results remain evidence, not reasons to retune the historical confirmation or substitute absolute R² for progression accuracy.
'''
(BASE/'STATUS_REPORT.md').write_text(report)
# Record every evidence report actually used without modifying original files.
paths=['reports/model_training_summary_20260906/REPORT.md','ablation_study/outputs/FEM_FREE_PROGRESS_REPORT.md','ablation_study/outputs/confirmation_two_anchor_evaluation_corrected_keys/REPORT.md','ablation_study/outputs/development_outer_full_mechanics_screen/SCREEN_ASSESSMENT.md','reports/J8A_RUN13_FEM_READINESS_REPORT.md','reports/LTPP_INSTRUMENTED_DATA_AUDIT.md','reports/FEM_INPUT_PARAMETER_LEDGER.md','reports/MATERIAL_CHARACTERIZATION_AUDIT.md','reports/PROPOSED_FEM_CALIBRATION_VALIDATION_PROTOCOL.md','02 - First test/src/fem_v2/solver.py','ablation_study/build_data.py','ablation_study/outputs/corrected_validation/data/controlled_data_manifest.json','02 - First test/controlled_revalidation/REVALIDATION_REPORT.md','02 - First test/fem_failure_diagnosis/DIAGNOSIS_REPORT.md','ablation_study/GOVERNING_EQUATIONS.md','pde_pinn_elastic/interface_research/TWO_LAYER_INTERFACE_REPORT.md','pde_pinn_elastic/configs/acceptance.yaml','02 - First test/src/extract_transverse_profiles.py']
(OUT/'existing_evidence_hashes.json').write_text(json.dumps({p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths},indent=2)+'\n')
import importlib.metadata
(OUT/'environment_versions.json').write_text(json.dumps({name:importlib.metadata.version(name) for name in ['numpy','pandas','pyarrow','scikit-learn','tabulate']},indent=2)+'\n')
print('Wrote STATUS_REPORT.md and MEASUREMENT_AUDIT.md')
print('Primary original target roundtrip max mm:',max_roundtrip)
