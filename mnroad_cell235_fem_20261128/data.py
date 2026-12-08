"""Read the MnDOT workbooks and register transverse ALPS profiles."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import median_filter

HERE = Path(__file__).resolve().parent
DEFAULT_DATA = HERE.parent / "01 - LTPP" / "Benjamin Data - MnRoad - Cell 235"
ANCHOR = pd.Timestamp("2018-10-30")
WIDTH = 12 * .3048
X = np.linspace(.20, WIDTH - .20, 181)
STATIONS = np.arange(7650, 8001, 50)
DATE_KEY = ["DAY", "LANE", "STATION"]

def sheet(folder, name, **kwargs):
    return pd.read_excel(folder / f"MnROAD 235 - {name}.xlsx", **kwargs)

def remove_datum(y):
    """Project out rigid elevation and tilt over the common transverse grid."""
    xc = X - X.mean()
    return y - y.mean(axis=-1, keepdims=True) - (y @ xc)[..., None] * xc / (xc @ xc)

def scans(folder):
    raw = sheet(folder, "Rutting - ALPS - Data")
    official = sheet(folder, "Rutting - ALPS - Results")
    points, summary = {}, []
    for key, g in raw.groupby(DATE_KEY):
        # Clock seconds can tick forward within a scan. A reset in the ordered
        # record numbers identifies a second scan of the same physical station.
        g = g.assign(seconds=pd.to_timedelta(g.HOUR_MIN_SEC))
        g = g.sort_values(["seconds", "RECORD_NO", "ID"])
        split = g.RECORD_NO.diff().le(0).cumsum()
        candidates = []
        for _, q in g.groupby(split):
            if len(q) < 550 or q.RECORD_NO.nunique() != len(q):
                continue
            q = q.assign(

                x=q.X_OFFSET_FT * (.3048 if key[1] == "Inside" else -.3048))
            q = q.sort_values("x")
            start = q.iloc[q.RECORD_NO.argmin()].HOUR_MIN_SEC
            valid = q.Z_DATA_IN.lt(6) & q.Z_DATA_IN.notna()
            usable = valid & q.x.between(X[0]-.012, X[-1]+.012)
            pos = q.x[usable].to_numpy()
            if len(pos) < 2 or pos[0] > X[0] or pos[-1] < X[-1] or np.diff(pos).max() > .025:
                continue
            z = np.interp(X, pos, median_filter(q.Z_DATA_IN[usable].to_numpy()*25.4, size=7, mode="nearest"))
            candidates.append((start, z, pos.size))
        values = official.loc[(official.DAY==key[0]) & (official.LANE==key[1]) &
                              (official.STATION==key[2])]
        for i, (start, z, n) in enumerate(candidates):
            pair = values[values.HOUR_MIN_SEC==start].set_index("WHEELPATH")
            depths = [pair.RUT_IN.get(w, np.nan)*25.4 for w in ("Inside", "Outside")]
            locations = [abs(pair.X_RUT_FT.get(w, np.nan))*.3048 for w in ("Inside", "Outside")]
            summary.append(dict(day=key[0], lane=key[1], station=key[2], scan=i+1, start=start,
                                samples=n, official_inner=depths[0], official_outer=depths[1],
                                official_inner_x=locations[0], official_outer_x=locations[1]))
            points[(*key, i+1)] = z
        if not candidates:
            summary.append(dict(day=key[0], lane=key[1], station=key[2], scan=0, samples=0))
    return pd.DataFrame(summary), points

def rut_operator(z, mode="halves"):
    """Upper-envelope wheelpath depths in mm, invariant to elevation and tilt."""
    def hull_gap(x, y):
        hull = []
        for i in range(len(x)):
            while len(hull) >= 2:
                a, b = hull[-2:]
                if (x[b]-x[a])*(y[i]-y[a]) < (y[b]-y[a])*(x[i]-x[a]):
                    break
                hull.pop()
            hull.append(i)
        return np.interp(x, x[hull], y[hull])-y
    halves = (X < WIDTH/2, X >= WIDTH/2)
    if mode == "lane":
        gap = hull_gap(X, z)
        return np.array([gap[m].max() for m in halves])
    return np.array([hull_gap(X[m], z[m]).max() for m in halves])

def forcing(folder, dates):
    """Daily logged passes and measured near-surface temperatures."""
    levels = np.array([5., 20., 35.])
    traffic = sheet(folder, "Traffic Data 2017-2020")
    traffic = traffic.loc[traffic.LANE=="Inside"].groupby("DATE_OF_TEST").COUNT_TRUCKS.sum()
    temps = []
    for year in range(2017, 2021):
        t = sheet(folder, f"Pavement Temp {year}", usecols=["DAY","HOUR","SEQ_2","SEQ_3"])
        t = t[t.HOUR.between(7, 16)]
        t[["SEQ_2","SEQ_3"]] = t[["SEQ_2","SEQ_3"]].apply(pd.to_numeric,errors="coerce")
        t[["SEQ_2","SEQ_3"]] = t[["SEQ_2","SEQ_3"]].where(t[["SEQ_2","SEQ_3"]].apply(lambda a:a.between(-40,75)))
        temps.append(t.groupby("DAY")[["SEQ_2","SEQ_3"]].mean().mean(axis=1))
    day = pd.DataFrame(index=pd.date_range("2017-08-18",max(dates)))
    day["passes"] = traffic.reindex(day.index).fillna(0)
    day["measured_temp_c"] = pd.concat(temps).reindex(day.index)
    day["temp_c"] = day.measured_temp_c.interpolate(limit_direction="both")
    # Temperature changes both response kernels and the rate of the assumed flow.
    t = day.temp_c.to_numpy()
    wt = np.maximum(0, 1 - abs(np.clip(t,5,35)[:,None]-levels)/15)
    incr = day.passes.to_numpy()[:,None]*np.exp(.04*(np.clip(t,-15,45)-20))[:,None]*wt
    day[[f"exposure_{int(v)}" for v in levels]] = incr
    exposure = pd.DataFrame(np.cumsum(incr,axis=0),index=day.index)
    return day, exposure.loc[dates].to_numpy()

if __name__ == "__main__":
    summary, scans_by_key = scans(DEFAULT_DATA)
    print(summary.groupby(["day","lane"]).agg(valid=("scan",lambda a:(a>0).sum()),
          published=("official_inner","count")).to_string())
    for mode in ["halves","lane"]:
        d = summary[summary.scan>0].copy()
        computed = np.array([rut_operator(scans_by_key[(r.day,r.lane,r.station,r.scan)],mode)
                             for r in d.itertuples()])
        obs = d[["official_inner","official_outer"]].to_numpy()
        for lane in ["Inside","Outside"]:
            for early in [True,False]:
                mask = (d.lane==lane) & ((d.day<=ANCHOR)==early)
                err = (computed-obs)[mask]
                print(mode,lane,early,'rmse',np.sqrt(np.nanmean(err**2)),
                      'bias',np.nanmean(err),'n',np.isfinite(err).sum())
    for _,q in summary.query("scan==0").iterrows():
        print("INCOMPLETE",q.day,q.lane,q.station)
