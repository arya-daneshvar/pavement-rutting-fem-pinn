"""Reconstruct Cell 235 truck passages and validate sensor-level moving-load FEM."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import sys
from pathlib import Path
from argparse import ArgumentParser
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from scipy.optimize import minimize
from scipy.interpolate import RegularGridInterpolator

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "mnroad_cell235_fem_20261128"
sys.path.insert(0, str(OLD))
from mechanics import truck_mesh, moduli, TIRE_SPECS, NU, interval_shape
from hex8 import Operator, elasticity
from data import DEFAULT_DATA, WIDTH, forcing, sheet

# The WorkStar drawing gives adjacent axle spacings in inches.
AXLES = .0254 * np.cumsum([0, 204.5, 54.5, 405, 50])
CHANNELS = ["235LE001", "235LE002", "235TE001", "235TE002", "235PG001", "235PG002"]
FIT = {"2017-11-27", "2019-03-29", "2019-04-26"}
GRID = np.arange(-4.5, 4.501, .025)


def load_pass(path):
    frame = pd.read_csv(path, skiprows=2, usecols=["Time", *CHANNELS])
    stamp = pd.to_datetime(frame.Time, format="%m/%d/%Y %H:%M:%S.%f")
    t = (stamp - stamp.iloc[0]).dt.total_seconds().to_numpy()
    y = frame[CHANNELS].to_numpy()
    dt = np.median(np.diff(t))
    assert np.all(np.diff(t) > 0) and np.isfinite(y).all()
    y = gaussian_filter1d(y, .004/dt, axis=0)
    y -= np.median(y[t < .2], axis=0)
    return str(stamp.iloc[0].date()), t, y, dt


def axle_clock(t, signal, dt):
    """Find five nominal axles using PG001 only, with a signed local detrend."""
    y = signal - gaussian_filter1d(signal, .22/dt)
    peaks = find_peaks(y, distance=.04/dt, prominence=4*np.median(abs(np.diff(y))))[0]
    peaks = peaks[np.argsort(y[peaks])[-30:]]
    if not len(peaks):
        return np.nan, np.nan, False, 0.
    # Candidate speed from observed first-to-second peak separation.
    separation = t[peaks][None,:] - t[peaks][:,None]
    i, j = np.where((separation > AXLES[1]/26) & (separation < AXLES[1]/1.4))
    if not len(i):
        return np.nan, np.nan, False, 0.
    starts = t[peaks[i]]
    speeds = AXLES[1]/separation[i,j]
    arrivals = starts[:,None] + AXLES[None,:]/speeds[:,None]
    strength = np.interp(arrivals, t, y, right=0)
    score = np.mean(strength, axis=1) + .55*np.min(strength, axis=1)
    best = score.argmax()
    start, speed = starts[best], speeds[best]
    def loss(q):
        return -np.mean(np.interp(q[0] + AXLES/q[1], t, y))
    result = minimize(loss, [start, speed], method="Powell",
                      bounds=[(start-.045, start+.045), (max(1.4,speed*.93), speed*1.07)],
                      options={"xtol": 1e-7})
    start, speed = result.x
    peaks = np.interp(start + AXLES/speed, t, y)
    noise = 1.4826*np.median(abs(y[t < .35] - np.median(y[t < .35])))
    good = (np.min(peaks) > max(.10*np.max(peaks), 6*noise)
            and start > .35 and start + AXLES[-1]/speed < t[-1]-.15)
    return start, speed, bool(good), float(np.min(peaks)/max(noise, 1e-12))



def pressure_timing(t, y, dt, start, speed, separation):
    """Independent check of the clock using the second pressure cell."""
    if not np.isfinite(start):
        return np.nan, np.nan
    p = y[:,4:6]-gaussian_filter1d(y[:,4:6],.22/dt,axis=0)
    time = np.arange(start-.12, start + AXLES[-1]/speed + .12, .004)
    aligned = np.interp(time,t,p[:,0])
    offsets = np.linspace(-.35,.35,71)
    candidate = np.interp(time[None,:]+(separation+offsets[:,None])/speed,t,p[:,1])
    candidate -= candidate.mean(axis=1,keepdims=True)
    aligned -= aligned.mean()
    norm = np.linalg.norm(aligned)*np.linalg.norm(candidate,axis=1)
    if not np.any(norm > 1e-12):
        return np.nan, np.nan
    correlation = np.divide(candidate @ aligned,norm,out=np.zeros_like(norm),where=norm>1e-12)
    best = correlation.argmax()
    return float(correlation[best]), float(offsets[best])

def integrals(axis, centres, width):
    return np.array([[interval_shape(a, b, centre-width/2, centre+width/2)
                      for a,b in zip(axis[:-1],axis[1:])] for centre in centres])


def nodal_weights(axis, centres, width):
    cell = integrals(axis, centres, width)
    out = np.zeros((len(centres), len(axis)))
    out[:, :-1] += cell[:, :, 0]
    out[:, 1:] += cell[:, :, 1]
    return out


def bank(mesh, sensors, p, temp, gauge_length_m=.10):
    """Reciprocity yields the exact FE response for each rectangular tire load."""
    E = moduli(p, temp)[mesh.layer]*1e6
    E[mesh.layer == 1] = moduli(p, 20 + .8*(temp-20))[1]*1e6
    op = Operator(mesh, elasticity(E, NU[mesh.layer]), np.full(mesh.nel, temp), direct=True)
    result, checks = [], []
    for i, s in enumerate(sensors.itertuples()):
        z = s.SENSOR_DEPTH_IN*.0254
        # Integrate strain over an assumed 100 mm gauge length and pressure
        # over a 152 mm circular footprint (equal-area rings).
        if i < 4:
            g,w = np.polynomial.legendre.leggauss(9)
            dx = .5*gauge_length_m*g if i >= 2 else np.zeros_like(g)
            dy = .5*gauge_length_m*g if i < 2 else np.zeros_like(g)
            w = w/2
        else:
            angle = np.linspace(0,2*np.pi,16,endpoint=False)
            radii = .0762*np.sqrt((np.arange(4)+.5)/4)
            dx = (radii[:,None]*np.cos(angle)).ravel()
            dy = (radii[:,None]*np.sin(angle)).ravel()
            w = np.full(len(dx),1/len(dx))
        x_nom = s.OFFSET_FT*.3048-WIDTH/2
        traces = []
        point = np.c_[abs(x_nom+dx),dy,np.full(len(dx),z)]
        # Obtain the sensor functional using the same trilinear basis as query_strain.
        xi, natural = [], []
        for axis, grid in enumerate((mesh.x,mesh.y,mesh.z)):
            ix = np.searchsorted(grid,point[:,axis],side="right")-1
            xi.append(ix)
            natural.append(2*(point[:,axis]-grid[ix])/np.diff(grid)[ix]-1)
        ids = (xi[2]*(len(mesh.y)-1)+xi[1])*(len(mesh.x)-1)+xi[0]
        from hex8 import shape
        component = 1 if i < 2 else 0
        weights = np.zeros(mesh.nd)
        for q, e, a in zip(np.array(natural).T, ids, w):
            _, strain = shape(q, mesh.size[e:e+1])
            direction = strain[0,component] if i < 4 else -op.C[e,2] @ strain[0]
            np.add.at(weights, mesh.dofs[e], a*direction)
        u, _, check = op.solve(weights)
        checks.append(check)
        uz = u[2:3*len(mesh.x)*len(mesh.y):3].reshape(len(mesh.y),len(mesh.x))
        for axle_lbs, centre, tires, width, pressure in TIRE_SPECS:
            length = axle_lbs*4.448221615/(2*tires*width*pressure)
            tx = sum(nodal_weights(mesh.x,[centre+d],width) for d in
                     ([0] if tires==1 else [-.155,.155]))
            ty = nodal_weights(mesh.y, GRID, length)
            tr = pressure * (ty @ uz @ tx.T).ravel()
            traces.append(tr*(1e6 if i < 4 else .001))
        result.append(traces)
    return np.asarray(result), checks


def main(args):
    args.out.mkdir(parents=True, exist_ok=True)
    paths = sorted((args.data / "Dynamic Data").glob("*/*.txt"))
    sensors = sheet(args.data, "Sensor Locations").set_index("SENSOR_ID").loc[CHANNELS].reset_index()
    summary, signals = [], {}
    separation = (sensors.STATION_FT.iloc[5]-sensors.STATION_FT.iloc[4])*.3048
    for path in paths:
        day,t,y,dt = load_pass(path)
        start,speed,ok,snr = axle_clock(t,y[:,4],dt)
        r, offset = pressure_timing(t,y,dt,start,speed,separation)
        summary.append(dict(file=path.name, date=day, samples=len(t), fs_hz=1/dt,
                            first_axle_s=start, speed_kmh=speed*3.6, clock_snr=snr,
                            timing_pass=ok, pg_pair_r=r, pg_lag_error_m=offset, split="calibration" if day in FIT else "holdout"))
        signals[path.name] = (t,y)
    audit = pd.DataFrame(summary)
    daily,_ = forcing(args.data,pd.to_datetime(sorted(audit.date.unique())))
    audit["temp_c"] = pd.to_datetime(audit.date).map(daily.temp_c)
    audit.to_csv(args.out/"pass_inventory.csv",index=False)
    params = pd.read_csv(OLD/"results/fwd_moduli.csv").query("lane=='Inside' and station==7700")
    p = params[["bound_scale","base_mpa","clay_mpa"]].to_numpy()[0]
    mesh = truck_mesh(refine="xz", extent=12)
    fields, numerics = {}, []
    for day, group in audit.groupby("date"):
        temp = group.temp_c.iloc[0]
        fields[day], checks = bank(mesh,sensors,p,temp)
        numerics.extend(dict(date=day,sensor=c,**v) for c,v in zip(CHANNELS,checks))
        print(day,temp,int(group.timing_pass.sum()),"of",len(group),flush=True)
    pd.DataFrame(numerics).to_csv(args.out/"equilibrium.csv",index=False)
    np.savez_compressed(args.out/"sensor_kernels.npz", chainage_m=GRID, axles_m=AXLES,
                        sensor_ids=CHANNELS, **fields)
    outputs = []
    for r in audit[audit.timing_pass].itertuples():
        t,y = signals[r.file]
        speed = r.speed_kmh/3.6
        for i,s in enumerate(sensors.itertuples()):
            dy = (s.STATION_FT - sensors.STATION_FT.iloc[4])*.3048
            dist = speed*(t-r.first_axle_s)-dy
            # Evaluate the axle train only in a common passage window.
            keep = (dist > -1.5) & (dist < AXLES[-1]+1.5)
            keep = np.flatnonzero(keep)[::4]
            d = dist[keep]
            pred = sum(np.interp(d-a, GRID, v, left=0,right=0)
                       for a,v in zip(AXLES,fields[r.date][i]))
            obs = y[keep,i].copy()
            obs -= np.median(obs[d < -.75])
            outputs.append(pd.DataFrame(dict(file=r.file,date=r.date,split=r.split,
                sensor=CHANNELS[i],distance_m=d,time_s=t[keep],measured_raw=obs,
                predicted_physical=pred)))
    wave = pd.concat(outputs,ignore_index=True)
    # The txt export lacks physical units and sensitivity factors. Learn one
    # signed scale per channel, pooled across calibration passes only.
    fit = wave[wave.split=="calibration"]
    gains = fit.groupby(["sensor","file"]).apply(lambda g: g.measured_raw @ g.predicted_physical /
        (g.predicted_physical @ g.predicted_physical),include_groups=False).groupby("sensor").median()
    wave["predicted_raw"] = wave.predicted_physical*wave.sensor.map(gains)
    wave.to_csv(args.out/"waveforms.csv.gz",index=False)
    results = []
    for key,g in wave.groupby(["date","split","file","sensor"]):
        obs = g.measured_raw.to_numpy()
        pred = g.predicted_raw.to_numpy()
        rms = np.sqrt(np.mean(obs**2))
        results.append(dict(**dict(zip(["date","split","file","sensor"],key)),
            raw_rms=rms, raw_rmse=np.sqrt(np.mean((obs-pred)**2)),
            nrmse=np.sqrt(np.mean((obs-pred)**2))/rms if rms else np.nan,
            r=np.corrcoef(obs,pred)[0,1] if np.std(obs)>1e-12 and np.std(pred)>1e-12 else np.nan,
            measured_peak_raw=np.max(abs(obs)), predicted_peak_raw=np.max(abs(pred)),
            predicted_peak_physical=np.max(abs(g.predicted_physical))))
    pd.DataFrame(results).to_csv(args.out/"waveform_metrics.csv",index=False)
    gains.rename("raw_units_per_fem_unit").to_csv(args.out/"channel_gains.csv")


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path,default=DEFAULT_DATA)
    cli.add_argument("--out", type=Path,default=HERE/"final_results")
    main(cli.parse_args())
