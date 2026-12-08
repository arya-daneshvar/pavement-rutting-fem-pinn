"""Summarize independent waveform checks and a bounded rutting sensitivity."""
from pathlib import Path
from argparse import ArgumentParser
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"mnroad_cell235_fem_20261128"))
from data import X, STATIONS, ANCHOR, DEFAULT_DATA, forcing, remove_datum, rut_operator, scans
from replay import paired, fit_models, stats

OUT = HERE/"final_results"


def summarize():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    inventory = pd.read_csv(OUT/"pass_inventory.csv")
    inventory["verified"] = inventory.timing_pass & inventory.pg_pair_r.ge(.7)
    inv = inventory.groupby("date").agg(files=("file","size"),clock_pass=("timing_pass","sum"),
                                         pg_confirmed=("verified","sum"),temp_c=("temp_c","first"))
    confirmed = inventory[inventory.verified]
    speed = confirmed.groupby("date").speed_kmh.agg(["min","median","max"])
    inv = inv.join(speed.add_prefix("speed_"))
    inv.to_csv(OUT/"date_inventory.csv")
    raw = pd.read_csv(OUT/"waveform_metrics.csv")
    select = raw[raw.file.isin(confirmed.file)]
    scores = select.groupby(["split","sensor"]).agg(
        passes=("file","size"), median_r=("r","median"), median_nrmse=("nrmse","median"),
        median_raw_peak=("measured_peak_raw","median"), median_fe_peak=("predicted_peak_physical","median"))
    scores.to_csv(OUT/"verified_waveform_summary.csv")
    raw.groupby(["split","sensor"]).agg(passes=("file","size"),median_r=("r","median"),
        median_nrmse=("nrmse","median")).to_csv(OUT/"all_clocked_waveform_summary.csv")
    select.groupby(["date","sensor"]).agg(passes=("file","size"),median_r=("r","median"),
        median_nrmse=("nrmse","median")).to_csv(OUT/"waveforms_by_date.csv")
    print(inv.round(3).to_string(),scores.round(3).to_string(),sep="\n",flush=True)

    wave = pd.read_csv(OUT/"waveforms.csv.gz")
    dates = inv.index[(inv.index >= "2020") & (inv.pg_confirmed>0)]
    if len(dates):
        day = dates[-1]
        candidates = confirmed[confirmed.date==day]
        name = candidates.loc[(candidates.speed_kmh-candidates.speed_kmh.median()).abs().idxmin(),"file"]
        fig, axes = plt.subplots(3,2,figsize=(10,7),sharex=True)
        for (channel,g),ax in zip(wave[wave.file==name].groupby("sensor"),axes.flat):
            elapsed = g.time_s - candidates.set_index("file").loc[name,"first_axle_s"]
            ax.plot(elapsed,g.measured_raw,color="#152b45",label="Measured",lw=1.1)
            ax.plot(elapsed,g.predicted_raw,color="#c9512b",label="FEM",lw=1.0)
            ax.set_title(channel,loc="left")
            ax.grid(alpha=.2)
        axes[0,0].legend(frameon=False)
        fig.supxlabel("Time from first axle crossing PG001 (s)")
        fig.supylabel("Baseline-corrected export units")
        fig.suptitle(f"Cell 235 | {day} held-out truck pass")
        fig.tight_layout()
        fig.savefig(OUT/"heldout_waveforms.png",dpi=190)
        plt.close(fig)
    return inv


def rut_sensitivity(inv, data):
    """Hypothetical 1/v duration law only on matching logged test dates."""
    root = HERE/"rut"
    register, traces = scans(data)
    records = []
    for row in register.query("lane == 'Inside' and scan == 1").sort_values(["day","station"]).itertuples():
        records.append(dict(day=row.day,station=row.station,
                            z=remove_datum(traces[(row.day,row.lane,row.station,row.scan)])))
    dates = pd.DatetimeIndex(sorted(register.day.unique()))
    daily,_ = forcing(data,dates)
    base = daily[["exposure_5","exposure_20","exposure_35"]].to_numpy()
    ids = daily.index.get_indexer(dates)-1
    fit, forecast = paired(records,dates,ANCHOR)
    with np.load(root/"truck_kernels.npz") as bank:
        assert np.array_equal(bank["station"],STATIONS)
        k = remove_datum(np.array([[np.interp(X,bank["x_m"],z) for z in s] for s in bank["elevation_mm"]]))
    k /= np.sqrt(np.mean(k*k))
    multiplier = np.ones(len(daily))
    impact = []
    for day,row in inv[inv.pg_confirmed.gt(0)].iterrows():
        date = pd.Timestamp(day)
        if date in daily.index and daily.at[date,"passes"]>0:
            loc = daily.index.get_loc(date)
            multiplier[loc] = 40/row.speed_median
            impact.append(dict(day=day,passes=daily.at[date,"passes"],median_test_speed_kmh=row.speed_median,
                               exposure_multiplier=multiplier[loc]))
    pd.DataFrame(impact).to_csv(OUT/"speed_sensitivity_inputs.csv",index=False)
    normalizer = base[daily.index<ANCHOR].sum()
    entries = []
    for variant,weights in [("Original exposure",base),("Test-day duration scenario",base*multiplier[:,None])]:
        models,_,_,_ = fit_models(k,weights/normalizer,ids,fit,neural=False)
        for model,design in models.items():
            profiles, rut = [], []
            for d0,d,s,rec,prior in forecast:
                prediction = prior["z"]+design[d,s]-design[d0,s]
                profiles.extend(prediction-rec["z"])
                rut.extend(rut_operator(prediction)-rut_operator(rec["z"]))
            entries.append(dict(variant=variant,model=model,profile_rmse_mm=stats(profiles)["rmse"],
                                trace_rut_rmse_mm=stats(rut)["rmse"]))
    table = pd.DataFrame(entries)
    table.to_csv(OUT/"speed_rutting_sensitivity.csv",index=False)
    print(table.to_string(index=False),flush=True)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=DEFAULT_DATA)
    inventory = summarize()
    rut_sensitivity(inventory, cli.parse_args().data)
