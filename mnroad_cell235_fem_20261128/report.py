"""Verify the run and render the Cell 235 report from its archived results."""
from argparse import ArgumentParser
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from data import ANCHOR, DEFAULT_DATA, HERE, STATIONS

MODELS = ["Persistence","FEM linear","FEM hardening","FEM neural","Field-only neural"]
TARGETS = ["Transverse profile","ALPS data rut","ALPS results rut","ALPS results rut, central"]
MONITOR="https://www.dot.state.mn.us/mnroad/data/field-monitoring.html"
ALPS="https://edocs-public.dot.state.mn.us/edocs_public/DMResultSet/download?docId=22123338"
CCPR="https://rosap.ntl.bts.gov/view/dot/57596/dot_57596_DS1.pdf"
TRUCK="https://edocs-public.dot.state.mn.us/edocs_public/DMResultSet/download?docId=38613721"
DYNAMIC="https://www.dot.state.mn.us/mnroad/data/dynamic-sensors.html"

def rmse(x):
    return float(np.sqrt(np.mean(np.square(x))))

def verify(directory,source):
    p=directory
    info=json.loads((p/"replay_protocol.json").read_text())
    assert info["prediction_sha256"]==hashlib.sha256((p/"profile_predictions.csv").read_bytes()).hexdigest()
    raw=pd.read_csv(p/"alps_scan_audit.csv",parse_dates=["day"])
    aa=raw[raw.scan==1]
    assert len(aa)==94 and not aa.duplicated(["day","lane","station"]).any()
    profile=pd.read_csv(p/"paired_profiles.csv",parse_dates=["day","anchor_day"])
    primary=profile[profile.run=="main"]
    assert np.all(primary.day>ANCHOR) and np.all(primary.anchor_day==ANCHOR)
    assert len(primary)==24*181*len(MODELS)
    assert set(primary.station.unique())==set(STATIONS)
    assert np.isfinite(primary[["actual_mm","predicted_mm"]]).all().all()
    zero=primary[primary.model=="Persistence"]
    assert np.array_equal(zero.anchor_mm,zero.predicted_mm)
    assert np.max(np.abs(primary.groupby(["day","station","model"]).error_mm.mean()))<1e-9
    rp=pd.read_csv(p/"rut_predictions.csv",parse_dates=["day","anchor_day"])
    assert len(rp[rp.run=="main"])==24*2*len(MODELS)
    assert (rp.trace_rut_pred_mm>=0).all()
    buckets=pd.read_csv(p/"daily_forcing.csv",parse_dates=["day"]).set_index("day")
    public=aa[aa.lane=="Inside"].groupby("day")[["official_inner","official_outer","trace_inner","trace_outer"]].mean()
    names=["fem_linear","fem_hardening","fem_neural"]
    with np.load(p/"daily_fem_state_weights.npz") as a:
        assert all(np.min(np.diff(a[s],axis=0))>=-1e-12 for s in names)
        numerics=json.loads((p/"numerics.json").read_text())
        gates={}
        for s in names:
            maxima=[]
            for st in STATIONS:
                maximum=[k["maximum_tensor_norm"] for k in numerics["kernels"] if k["station"]==st]
                maxima.append(float(a[s][-1]@maximum))
            gates[s]=max(maxima)
    def trstats(df):
        return {str(d.date()):{"n":len(g),"rmse_mm":rmse(g.error_mm)}
                    for d,g in df.groupby("day")}
    check_keys=["loaded_equilibrium","unloaded_equilibrium","loaded_energy_error","unloaded_energy_error"]
    residual={k:max(c[k] for c in numerics["kernels"]) for k in check_keys}
    assert max(residual.values())<1e-8
    assert min(c["minimum_weighted_dissipation"] for c in numerics["kernels"])>=-1e-10
    assert pd.read_csv(p/"fwd_moduli.csv").shape[0]==16
    ctl=pd.read_csv(p/"outside_lane_control.csv")
    fwd=pd.read_csv(p/"fwd_bowls.csv",parse_dates=["day"])
    fir=fwd[(fwd.split=="fit") & (fwd.lane=="Inside")]
    flr=fwd[(fwd.split=="diagnostic") & (fwd.lane=="Inside")]
    def fwdstats(g):
        e=g.model_um-g.actual_um
        return dict(n=len(g),rmse_um=rmse(e),relative_rmse_percent=100*rmse(e/g.actual_um))
    gg=primary.groupby(["day","station","model"]).error_mm.apply(rmse).unstack()
    fixed=pd.read_csv(p/"full_timeline_profiles.csv",parse_dates=["day","origin_day"])
    fixed["error_mm"]=fixed.predicted_mm-fixed.actual_mm
    z=fixed[(fixed.day>ANCHOR)&(fixed.origin_day<pd.Timestamp("2018-01-01"))]
    fixed6={k:rmse(g.error_mm) for k,g in z.groupby("model")}
    both=rp[(rp.run=="main")&(rp.model=="Persistence")]
    diag=dict(inside_scans=int(sum(aa.lane=="Inside")),outside_scans=int(sum(aa.lane=="Outside")),
       nonprimary_usable_duplicate_scans=int(sum(raw.scan>1)),registered_holdout_profiles=24,
       registered_holdout_ruts=48,official_paired_ruts=int(both.official_rut_pred_mm.notna().sum()),
       official_central_paired_ruts=int((both.official_location_m.between(.3,3.4)&
                                         both.official_anchor_location_m.between(.3,3.4)).sum()),
       observed_survey_means=[dict(day=str(d.date()),passes_before_survey=int(buckets.loc[buckets.index<d,"passes"].sum()),
                              **{k:round(float(v),5) for k,v in y.items()}) for d,y in public.to_dict("index").items()],
       unloaded_control_profile_rmse_mm=rmse(ctl.profile_rmse_mm),
       unloaded_control_rut_rmse_mm=rmse(ctl[["trace_inner_change_mm","trace_outer_change_mm"]].to_numpy()),
       fwd_inside_november_fit=fwdstats(fir),fwd_inside_later_diagnostic=fwdstats(flr),
       fwd_november_gps_match_abs_max_ft=float(fwd.loc[fwd.split=="fit","delta_station_ft"].abs().max()),
       fwd_refinement_change=json.loads((p/"fwd_numerics.json").read_text())["relative_bowl_refinement_change"],
       three_dimensional_FEM=numerics["sensitivity"],
       equilibrium_and_energy_max_residuals=residual,
       gauss_point_permanent_strain_upper_bound=gates,
       station_survey_profile_wins_over_persistence={m:int((gg[m]<gg.Persistence).sum()) for m in MODELS if m!="Persistence"},
       profile_rmse_by_day={m:trstats(primary[primary.model==m]) for m in MODELS},
       fixed_first_2017_profile_anchor_holdout_rmse_mm=fixed6,
       source_sha256={path.name:hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(source.iterdir()) if path.is_file()})
    (p/"verified_diagnostics.json").write_text(json.dumps(diag,indent=2))
    return diag

def make_report(p, out, d):
    import markdown
    import pymupdf as pdf
    m=pd.read_csv(p/"metrics.csv")
    values=m[m.run=="main"].pivot(index="model",columns="target",values="rmse").loc[MODELS,TARGETS]
    early=m[m.run=="early"].pivot(index="model",columns="target",values="rmse")
    source=d["observed_survey_means"]
    official=d["official_paired_ruts"]
    central=d["official_central_paired_ruts"]
    mesh=d["three_dimensional_FEM"]["directional_xz_refinement"]
    edge=d["three_dimensional_FEM"]["domain_expansion"]
    maxeq=max(d["equilibrium_and_energy_max_residuals"].values())
    fv1=d["fwd_inside_november_fit"]
    fv2=d["fwd_inside_later_diagnostic"]
    observed=["| Survey | Truck passes before survey | Inner rut (mm) | Outer rut (mm) |",
              "|---|---:|---:|---:|"]
    observed += [f"| {s['day']} | {s['passes_before_survey']:,} | {s['trace_inner']:.2f} | {s['trace_outer']:.2f} |" for s in source]
    metrics=["| Model | Profile | Trace-derived rut | MnDOT rut | MnDOT rut, central picks |",
             "|---|---:|---:|---:|---:|"]
    metrics += ["| "+name+" | "+" | ".join(f"{a:.3f}" for a in values.loc[name])+" |" for name in MODELS]
    p1=f"""# MnROAD Cell 235
## Transverse rutting under measured truck traffic

<div class="lead">The 3D model reproduced some early rut growth. The October 2018 survey remained a strong baseline for later profile shape. The FEM-guided neural law offered little practical gain over that baseline.</div>

### Held-out RMSE in millimetres

{chr(10).join(metrics)}

The main comparison used the October 30, 2018 profile at each station, then withheld May and October 2019 and May 2020. Eight stations were scored individually on every date, giving 24 transverse cuts, 48 trace-derived wheelpath depths and {official} anchored published depths. The station-surveys and adjacent transverse samples are correlated.

The published-depth sensitivity discarded three comparisons sharing the same October 2018 inner-wheelpath pick at 78+00. MnDOT reported a 13.84 mm depth just 0.089 m from the centreline, where the raw scan shows a discontinuity. The other {central} comparisons use published picks from 0.30–3.40 m. The unfiltered column retains the original values.

### Earlier origin test

With June 2018 as the cutoff, the linear FEM reduced October trace-derived rut RMSE from **{early.loc['Persistence','ALPS data rut']:.3f}** to **{early.loc['FEM linear','ALPS data rut']:.3f} mm**. Profile RMSE changed from **{early.loc['Persistence','Transverse profile']:.3f}** to **{early.loc['FEM linear','Transverse profile']:.3f} mm**. One growth interval was available to estimate the rate in that replay.
"""
    f17=d["fixed_first_2017_profile_anchor_holdout_rmse_mm"]
    p2=f"""# Measured evolution by station
Using the first usable survey at each station as the only profile anchor, the dashed lines replay the fitted hardening FEM. At the six stations observed in October 2017, late-date profile RMSE was {f17['FEM hardening']:.2f} mm for the hardening FEM, {f17['Persistence']:.2f} mm for persistence and {f17['Field-only neural']:.2f} mm for the field-only neural model. The model parameters in this sensitivity were still fitted through October 2018.

<figure>Profile_evolution.png</figure>
"""
    p3="""# Held-out profiles by station
The May 2020 comparison uses the October 2018 profile at each station. Each panel shows the observed later trace, the October persistence baseline and predictions from the hardening FEM and FEM-guided neural law.

<figure>May_2020_station_profiles.png</figure>
"""
    pr="""# Rut depth by wheelpath
The solid lines show rut depth measured from the registered transverse scans. Dashed and dotted lines show the two FEM-based predictions after the October 2018 cutoff. This comparison applies the same depth calculation to the measured and simulated surfaces.

<figure>Wheelpath_rut_timeline.png</figure>
"""
    p4=f"""# Loading, observations and numerical checks

### What went into the FEM

- A bonded, 3D hexahedral section with 38 mm HMA, 102 mm emulsion-stabilized cold central plant recycling (CCPR), 305 mm aggregate and clay subgrade. FWD stiffness was fitted separately at each station from the two November 2017 sessions using a four-layer axisymmetric model, a near-40 kN drop and nine offsets. The fixed HMA-to-CCPR modulus ratio and temperature slopes were assumed. GPS supported the ordering of FWD indices 1–8 along the eight ALPS stations, within {d['fwd_november_gps_match_abs_max_ft']:.1f} ft in November.
- The WorkStar truck's five axle weights and the daily recorded inside-lane truck counts drove a swept quasi-static load. Tire tread widths, lateral wander and pad geometry approximated the contact. Temperature channels SEQ_2 and SEQ_3 supplied a daytime proxy and three temperature-dependent stiffness states. The measured loads and temperatures through the day before each survey were supplied to the replay.
- Nonnegative, cumulative permanent eigenstrain followed an assumed dissipative stress-proportional law. The unloaded FEM re-equilibrated this field to estimate permanent surface change. Relative layer susceptibility, Poisson ratios, thermal slopes and wander were prescribed. The law was one-way and did not feed residual stress back into subsequent deformation.
- Solver equilibrium and work-energy relative residuals stayed below {maxeq:.1e}. The FWD bowl changed {100*d['fwd_refinement_change']:.2f}% on refinement at the test station. The refined 3D shape changed {100*min(mesh):.1f}–{100*max(mesh):.1f}% in the additional local transverse/depth mesh check and less than {100*max(edge):.2f}% under domain expansion. Those are one-station checks. Inside-lane FWD RMSE was {fv1['rmse_um']:.1f} µm in November and {fv2['rmse_um']:.1f} µm across later sessions without stiffness updating.

### What was measured

{chr(10).join(observed)}

Reported means summarize available inside-lane station observations. Every fit and comparison kept the station-level traces. The observation step removed a rigid height and crossfall, applied a seven-sample median filter to native points, and scored the common 0.20–3.46 m interior on a 181-point grid. Rut depth was recomputed using the upper envelope within each lane half. Published depths were scored separately by adding the modeled rut change to the published anchor. MnDOT’s specific spreadsheet processing can yield different absolute depths. The no-routine-truck outside lane had **{d['unloaded_control_profile_rmse_mm']:.3f} mm** profile-change RMSE against its own October anchor, indicating the scale of background variation and measurement effects.
"""
    p5=f"""# What a PINN can learn from Cell 235

The pilot learned a small, positive hardening rate from early ALPS profiles, regularized by the FEM trajectory. Those rates drive the permanent strain histories. The FEM's equilibrated fields supply the displacement decoder. A matched field-only neural model learned its transverse basis from the early profiles.

The three late surveys follow a plateau. Anchored to October 2018, the FEM-guided neural model beat the field-only model and offered almost the same late-profile performance as persistence. With the 2017 anchor, the field-only model captured more of the accumulated shape change. The measured early change contains transverse asymmetry that the symmetric truck and material assumptions cannot represent. The ability to identify an irreversible constitutive law from these data remains unverified.

Benjamin Worel's email identifies ALPS as the preferred rut reference. Pathways supplied lane/run statistics and LISA supplied longitudinal ride information. Neither was used as a transverse elevation target. The supplied dynamic workbook gives sensor locations only. The 2017–2021 truck-test waveforms mentioned by Benjamin were unavailable from the supplied folder, email attachments and the linked directory at the time of the analysis.

### The decisive test

1. Match the raw waveforms to the instrument IDs, axle timing, measured lateral offset and speed. Extract baseline-corrected peaks and check sensor validity. Cell 235 lists longitudinal and transverse gauges and vertical pressure cells around station 77+00. Reconcile installation depths and historical quality flags with MnDOT.
2. Calibrate transient recoverable response against FWD and selected truck-test runs. Hold out whole truck-test dates. Test stress and strain amplitudes and recovery before using them to supervise model internals.
3. Fit a low-parameter irreversible evolution law to early ALPS and, if available, independent lab permanent-deformation data. Hold out later surveys and a second cell with active rut growth. Compare against persistence, the calibrated FEM and a data-only model with the same observation history.

### Sources

- [MnDOT field monitoring]({MONITOR}) and [ALPS procedure]({ALPS})
- [NRRA Cold Central Plant Recycling report]({CCPR})
- [MnROAD semi tractor-trailer description]({TRUCK})
- [MnDOT dynamic instrumentation]({DYNAMIC})
"""
    sections=[p1,p2,p3,pr,p4,p5]
    (p/"Report.md").write_text("\n\n".join(sections[:1]+[s.replace("<figure>","![Station-level comparison](").replace("</figure>",")") for s in sections[1:]]))
    css="""
    body { font-family: sans-serif; color: #172c41; font-size: 11pt; line-height: 1.22; }
    h1 { font-size: 33pt; margin: 0 0 7pt; color: #14263a; }
    h2 { font-size: 18pt; margin: 0 0 15pt; color: #116c86; font-weight: normal; }
    h3 { font-size: 13pt; color: #116c86; margin: 13pt 0 6pt; }
    p { margin: 0 0 8pt; } li { margin-bottom: 5px; }
    .lead { background:#edf6f8; border-left:4px solid #116c86; padding:10px;
            margin:5px 0 10px; font-size:15pt; }
    table { border-collapse: collapse; width:100%; margin: 5pt 0 9pt; }
    th { background:#eaf1f5; text-align:left; }
    td, th { border-bottom: 1px solid #becbd5; padding: 5px 9px; }
    a { color:#116c86; }
    """
    doc=pdf.open()
    for i,section in enumerate(sections):
        page=doc.new_page(width=950,height=650)
        page.insert_text((43,34),"MNROAD  /  CELL 235   •   FIELD REPLAY",fontsize=9,color=(.14,.39,.48))
        page.draw_line((43,46),(907,46),color=(.72,.8,.85),width=.65)
        filename=None
        if "<figure>" in section:
            head,tail=section.split("<figure>")
            filename=tail.split("</figure>")[0]
            section=head
        region=pdf.Rect(43,63,907,601 if filename is None else 164)
        spare,scale=page.insert_htmlbox(region,markdown.markdown(section,extensions=["tables"]),css=css,scale_low=.87)
        if spare<0:
            raise RuntimeError(f"Page {i+1} does not fit")
        if filename:
            page.insert_image(pdf.Rect(38,153,910,601),filename=str(p/filename),keep_proportion=True)
        page.draw_line((43,611),(907,611),color=(.72,.8,.85),width=.65)
        page.insert_text((43,630),"28 NOVEMBER 2026",fontsize=9,color=(.35,.45,.54))
        page.insert_text((878,630),f"{i+1} / {len(sections)}",fontsize=9,color=(.35,.45,.54))
    doc.set_metadata({"title":"MnROAD Cell 235 — Transverse rutting under measured truck traffic",
                      "subject":"Station-level finite element replay and neural rate pilot"})
    doc.save(out,garbage=4,deflate=True)
    return values,early

if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--data",type=Path,default=DEFAULT_DATA)
    cli.add_argument("--out",type=Path,default=HERE/"results")
    cli.add_argument("--pdf",type=Path,default=HERE.parent/"MnROAD_Cell_235_Report.pdf")
    a=cli.parse_args()
    verified=verify(a.out,a.data)
    make_report(a.out,a.pdf,verified)
