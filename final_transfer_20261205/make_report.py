from pathlib import Path
import pandas as pd
H=Path(__file__).resolve().parent
m=pd.read_csv(H/'scores.csv')
c=pd.read_csv(H/'contrasts.csv')
def table(d):
    return d.to_markdown(index=False,floatfmt='.3f')
def scores(setting):
    a=m.query("setting==@setting and role in ['section_holdout','training_site_later']").copy()
    a['scores']=a.apply(lambda r:f'{r.RMSE:.2f} / {r.MAE:.2f} / {r.bias:+.2f}',axis=1)
    return a.pivot(index='model',columns=['role','mode'],values='scores').fillna('—').to_markdown()
report="""# Does the Cell 235 accumulation law transfer to LTPP?

**Verdict. The experiment found no reliable improvement over a matched generic FEM prior.** On the 18 held-out physical sections the MnROAD-informed PINN changed section-balanced RMSE by +0.012 mm with a prior survey and −0.082 mm at cold start. The paired 95% intervals were [−0.003, +0.032] and [−0.222, +0.050] mm. Cold-start boosted trees beat the informed PINN by 1.218 mm [0.296, 2.278]. The frozen shape with unit LTPP gain did worse still. These conclusions concern a previously studied cohort and the tested transfer rule.

## What the instruments constrain

The instrument workbook and all 69 timestamped pass files contain two longitudinal strain, two transverse strain and two pressure channels. The dynamic headers contain time, channel IDs and raw values. All six workbook rows carry IGNORE_SENSOR=1 dated September 2026, after removal in 2021. The flag's reason is undocumented. No channel records vertical displacement. The raw pre- and post-axle readings, within-window spans, station-specific timing and metadata are in sensor_windows.csv. The two end windows use the first and last 0.2 s of each record. The records last about 5–20 s. Fifty passes have a clock confirmed by the second pressure gauge. Their estimated observation time after the last axle at the sensor ranges from 0.24 to 18.20 s. A short tail can include elastic or viscoelastic recovery, baseline drift and noise. There is no continuous zero between passes, documented drift correction, raw-to-engineering conversion or long-term post-unload reference. A fitted signed gain and subtraction of the initial baseline suffice for checking pulse shape only.

| Channel | Workbook depth | Median held-pass correlation | Median normalized RMSE | Observable |
|---|---:|---:|---:|---|
| PG001 | 12 in | .975 | .327 | Pressure, also used to set axle clock |
| PG002 | 12 in | .952 | .386 | Independent pressure timing |
| LE001 | 4 in | −.073 | 1.004 | Weak longitudinal waveform agreement |
| LE002 | 4 in | .882 | .571 | Longitudinal transient response |
| TE001 | 4 in | .071 | 1.015 | Weak transverse waveform agreement |
| TE002 | 4 in | .114 | .991 | Weak transverse waveform agreement |

Waveform scores use 24 passes on three held-out 2020 dates after gain calibration on 26 earlier passages. The construction description places strain gauges deeper than the workbook. None of the six gauges identifies layer-specific accumulation. The unloaded ALPS surface is the measured permanent-change proxy. It also contains survey variability and seasonal surface change.

## Cell 235 calibration and chronological replay

The raw ALPS workbooks reproduced 46 registered inside-lane profiles. Each profile retains its station, first complete scan, a shared 181-point lateral grid, and removal of rigid elevation and tilt. Absolute settlement is consequently unobservable. Reused 3D station kernels preserve all eight FWD fits, the recorded plate stress and the assumed nominal swept five-axle loading. The eigenstrain layer weights and 0.10 m wander are model assumptions. Each October forecast starts from that station’s observed October 30, 2018 profile. Three later complete dates supply 24 profiles and 48 wheelpath depths. The MnROAD replay conditions on logged exposure through the day before each survey, so it tests the response to realized loading.

**Only two distinct calendar intervals constrain the October law** (six and eight station pairs). The stations share the same exposure history. Fitting minimizes squared full-profile change, preserving whole profiles. The scalar scale multiplies the station/temperature kernel. The normalized exposure sums inside-lane truck counts weighted by exp[0.04(T−20)] with clipped pavement °C and interpolation between 5, 20 and 35 °C kernels. The October normalization is 7,914.89 equivalent temperature-weighted passes and 0.10761 mm kernel RMS. In the power-law fit, increments of cumulative exposure to power p are apportioned among that day's temperature kernels. For each p we fit one nonnegative scale.

| October-calibrated model | Full profile RMSE, mm | Wheelpath RMSE, mm |
|---|---:|---:|
| Persistence | .451 | .791 |
| Unit-scale linear FEM reference | .808 | .915 |
| Exposure-proportional FEM, fitted scale | .582 | .807 |
| Legacy exponential hardening FEM | .487 | .779 |
| Profiled power hardening FEM | .481 | .781 |

The original fitted exponential law has scale 1.017 and decay 1.263 per normalized exposure. The power profile minimized at the tested boundary p=.10 with scale 2.114; p=1 gave scale .491. Across the whole grid the two-interval fitting RMSE varied only from 1.103 to 1.121 mm. For the first interval alone it varied by .002 mm; for the second every exponent fit best at zero scale. The exponent therefore failed the frozen identifiability criterion. **The transferred p=1 is a fallback fixed shape, not a measured hardening exponent.** The grid is a sensitivity range, not a probability interval.

Refitting after removing the temperature rate multiplier or shrinking station differences in overall stiffness left the profiled October holdout at .484 and .481 mm full-profile RMSE respectively. The stiffness perturbation scales all layers at a station together, halfway toward the median bound stiffness on a log scale. Under the implemented linear elasticity and stress-over-modulus flow rule the displacement basis scales exactly inversely. These checks leave differential layer stiffness unresolved. Each wheelpath uses the same half-lane upper-envelope operator on predicted and observed profiles.

Across all remaining dates after each cutoff, profile RMSE for persistence / exposure-proportional / profiled hardening was 1.278 / 1.530 / 1.310 mm (June 2018), .451 / .582 / .481 (October 2018), .421 / .449 / .427 (May 2019), and .548 / .631 / .576 (October 2019). The early-cutoff value spans a longer horizon. For individual horizons and stations see mn_date.csv, mn_station.csv and mn_station_dates.csv.

## Transfer, origins and splits

MnROAD measures station-specific profile changes under a swept WorkStar axle system on a recycled pavement. LTPP supplies section-mean wheelpath depths under mixed fleet exposure. Its qualified 2D FEM basis is measured in simulated mm at one million equivalent axles and 100 °F using a nominal 700 kPa surface load. Its effective pavement temperature is historical mean air temperature +20 °C, converted to °F, and its rate uses (T_F/100)^1.5606. The LTPP operator takes the maximum of two published side means. Its FEM uses a whole-lane envelope with side maxima and adds increments to side-depth anchors; it cannot reconstruct the anchored transverse geometry. The MnROAD half-lane envelope, thermal weighting, normalized RMS kernels, passes, relative layer flow weights and loading geometry have no verified absolute conversion into this LTPP basis. The experiment therefore transfers only the constant marginal exposure shape. Frozen-shape predictions retain the LTPP unit FEM gain with zero LTPP rut fitting. The matched PINNs learn the gain on LTPP and differ only in the exponent-penalty center (.4791 or 1). The common exponent range is .05–1.40. Three identical seeds, a 24/16-unit gain network, optimization budget and development-only checkpoint selection are shared.

Of 526 eligible rows, 443 have numerically qualified FEMs. Splits keep all construction cycles of a physical section together. Cold start uses 264 training rows on 59 sections, 73 development rows on 20 sections, 66 holdout rows on 18 sections and 40 later rows on 40 training sections. Requiring a prior survey removes one training row and one development row. Anchors are the latest same-cycle survey available by the one-year forecast origin and after recorded traffic start. Cold start assumes zero at traffic start and omits historical rut from the new networks. Traffic projects the pre-origin five-year median annual kESAL rate (divided by 1,000 for millions); climate uses up to ten completed years. Both windows were independently rebuilt from annual tables on all 443 rows. Database publication timestamps remain unknown.

The section-FEM comparison assumes retrospective construction-cycle geometry and material summaries were available as built. Their test dates cannot all be verified. The origin sensitivity removes these covariates and uses one fixed 150 mm asphalt / 350 mm base reference pavement with 3000/200/80 MPa moduli for every road. This preserves the same target rows and avoids admitting undated section stiffness through the FEM basis.
"""
report+='\n## LTPP results\n\nEach cell gives section-balanced RMSE / MAE / signed prediction-minus-observation bias, all in mm. Later training-site surveys are reported separately. In anchored forecasts the predicted-minus-observed change has exactly the same residual as absolute depth because both use the same measured anchor. The paired file retains both change values.\n\n'+scores('section')
report+='\n\n**Origin sensitivity with undated section properties removed**\n\n'+scores('origin')
report+='\n\n**Paired physical-section bootstrap, held-out sections.** Differences are informed PINN minus comparator in mm. Sampling resamples the same 18 sections for both models over 10,000 draws; intervals exclude retraining and measurement uncertainty.\n\n'+table(c.query("role=='section_holdout' and model=='MnROAD'")[['setting','mode','comparator','delta','low','high']])
report+="""

The origin sensitivity gave a larger cold-start reduction against the generic prior (−.898 mm), with an interval spanning zero. It also increased cold-start error on later training-site surveys. With an anchor, the origin-only informed PINN was .017 mm worse than its matched generic counterpart. Neither test establishes a transportable improvement. The reproducible positive finding is the transient pressure response and a limited constraint on net surface change at Cell 235. Internal permanent strains remain simulated.

## Verification and reproduction

From this directory within the original project, run the following with Python, NumPy, pandas, SciPy, PyTorch, scikit-learn, joblib, matplotlib, tabulate and openpyxl installed. The copied legacy results keep prior runs intact.

    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    python3 ../ltpp_fem_pinn_20261205/verify.py --results legacy_replay
    python3 mnroad.py
    python3 ltpp.py
    python3 audit_inputs.py
    python3 verify_results.py
    python3 make_report.py

The verification replays the legacy PINN, recomputes its original 52 score rows, checks split and manifest identity, independently rebuilds registered observations and annual histories, reloads all new neural checkpoints and trees, and compares section aggregation with inverse-section-size weighting. Parameter profiles, full MnROAD predictions, matched LTPP predictions, frozen protocol, fit steps, weights, checks and figure accompany this report. A rerun replaces outputs only within this new directory.
"""
(H/'MnROAD_LTPP_Transfer_Report.md').write_text(report)
