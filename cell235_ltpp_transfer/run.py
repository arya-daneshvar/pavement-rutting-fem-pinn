"""Chronological transfer of the Cell 235 surface-response PINN to LTPP 27-6251."""
from argparse import ArgumentParser
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE = ROOT/'cell235_fem_free'
sys.path[:0] = [str(SOURCE), str(ROOT)]
from predict import X, WIDTH, THICKNESS, daily_exposure, predict
from ablation_study.wire_rut import normalize_profile, wire_reference_depths

SECTION = '27_6251_CN1'
CUTOFF = pd.Timestamp('1995-03-30')
PROFILE_SOURCE = ROOT/'ablation_study/outputs/confirmation_two_anchor_profile_extraction/transverse_profiles.parquet'
FEATURE_SOURCE = ROOT/'final_transfer_20261205/section/anchored/inputs.csv'
MODEL_SOURCE = SOURCE/'expanded/model.json'
FWD_SOURCE = ROOT/'mnroad_cell235_fem_20261128/results/fwd_moduli.csv'
AXLES = np.array([11700., 17650, 16450, 16800, 17100])
ESAL_PER_PASS = float(np.sum((AXLES/18000.)**4))


def acquire(section):
    cols = ['section_id', 'SURVEY_DATE','INDEX_STATION_M','x_m','elevation_mm',
            'initial_fem_profile_usable','wire_roundtrip_within_tolerance',
            'SECTION_STAT_INCLUDE_FLAG','LLH_DEPTH_WIRE_REF','RLH_DEPTH_WIRE_REF']
    d = pd.read_parquet(PROFILE_SOURCE, columns=cols)
    d = d[(d.section_id == section) & d.initial_fem_profile_usable &
          d.wire_roundtrip_within_tolerance & d.SECTION_STAT_INCLUDE_FLAG.astype(str).eq('1')]
    profiles = {}
    for (date, station), group in d.groupby(['SURVEY_DATE','INDEX_STATION_M']):
        # Native distance increases from the outside shoulder, opposite
        # the wire operator's LLH-to-RLH transverse order.
        group = group.sort_values('x_m', ascending=False)
        x, z = -group.x_m.to_numpy(), group.elevation_mm.to_numpy()
        if len(x) < 3 or (np.diff(x) <= 0).any():
            raise ValueError(f'Unexpected transverse grid for {(date,station)}')
        depths = wire_reference_depths(x,z)
        official = group[['LLH_DEPTH_WIRE_REF','RLH_DEPTH_WIRE_REF']].iloc[0].to_numpy(float)
        np.testing.assert_allclose([depths['LLH'],depths['RLH']], official, atol=.51)
        profiles[(pd.Timestamp(date),float(station))] = (x,z,official)
    data = pd.read_csv(FEATURE_SOURCE,parse_dates=['origin_date','target_date'])
    return profiles, data[data.section_id == section].sort_values(['origin_date','target_date'])


def forecast_forcing(data, origin):
    row = data[data.origin_date <= origin].iloc[-1]
    return float(row.historical_annual_kesal*1000/365.25/ESAL_PER_PASS), float((row.assumed_T_F-32)*5/9), row


def paired(profiles, anchor, dates):
    return [(date,station,profiles[anchor,station],obs)
            for (date,station),obs in profiles.items() if date in dates and (anchor,station) in profiles]


def latent(model, anchor, target, days_rate, temp, moduli, decay_clock, initial_days=0):
    # The pretrained time dependence is evaluated with a rescaled exposure clock.
    # The corresponding amplitude is adapted separately against local surveys.
    daily = [days_rate*decay_clock,temp]
    payload = dict(thickness_m=THICKNESS,stations=[dict(station=0,moduli_mpa=moduli,
        initial_mm=np.zeros_like(X),history_days=[daily]*initial_days,days=[daily]*(target-anchor).days)])
    return np.asarray(predict(model,payload)['stations'][0]['profile_mm'])/decay_clock


def compare(rows, profiles_delta, model_name, gain, extra=None):
    results = []
    for date,station,anchor,target in rows:
        x, observed, official = target
        anchor_x, anchor_z, official_anchor = anchor
        dx = np.interp(anchor_x, X-WIDTH/2, profiles_delta[date])
        updated = anchor_z+gain*dx
        observed_profile = normalize_profile(x,observed)
        z = normalize_profile(x,np.interp(x,anchor_x,updated))
        rut_prediction = wire_reference_depths(anchor_x,updated)
        rut_anchor = wire_reference_depths(anchor_x,anchor_z)
        err_profile = float(np.mean((z-observed_profile)**2))
        for side, actual, base in zip(('LLH','RLH'),official,official_anchor):
            prediction = max(0., float(base+rut_prediction[side]-rut_anchor[side]))
            if extra is not None:
                prediction = max(0.,float(base+extra[side][date]))
            results.append(dict(date=date,station=station,model=model_name,side=side,
                                observed_mm=actual,predicted_mm=prediction,anchor_mm=base,
                                profile_mse=err_profile if extra is None else np.nan))
    return pd.DataFrame(results)


def loss_gain(rows, delta):
    def objective(gain):
        p = compare(rows,delta,'fit',gain)
        return np.mean((p.predicted_mm-p.observed_mm)**2)
    # Rut maxima can change location. Bracket every coarse local minimum.
    grid = np.linspace(0, 50, 51)
    values = np.array([objective(x) for x in grid])
    candidates = [0., 50.]
    for index in range(len(grid)):
        lower, upper = max(0,index-1), min(len(grid)-1,index+1)
        if values[index] <= values[lower] and values[index] <= values[upper]:
            if values[lower] == values[index] == values[upper]:
                continue
            bounds = (grid[lower],grid[upper])
            result = minimize_scalar(objective,bounds=bounds,method='bounded',options={'xatol':1e-5})
            candidates.append(float(result.x))
    return min(candidates,key=objective)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--section', default=SECTION)
    cli.add_argument('--origin', type=pd.Timestamp, default=CUTOFF)
    cli.add_argument('--output', type=Path, default=HERE)
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    origin = args.origin
    profiles, data = acquire(args.section)
    dates = sorted({date for date,_ in profiles})
    calibration = [date for date in dates if date <= origin]
    test = [date for date in dates if date > origin]
    assert len(calibration)==3 and calibration[-1]==origin and test
    first = calibration[0]
    frozen = json.loads(MODEL_SOURCE.read_text())
    fwd = pd.read_csv(FWD_SOURCE).query("lane == 'Inside'")
    reference = fwd[['hma_20_mpa','ccpr_20_mpa','base_mpa','clay_mpa']].median().to_numpy()
    rate_fit,temp_fit,descriptor = forecast_forcing(data,first)
    rate_test,temp_test,origin_forcing = forecast_forcing(data,origin)
    # The LTPP layer system is represented by the Cell 235 reference geometry.
    # Direct LTPP stiffness extrapolation is scored as a sensitivity only.
    direct = [descriptor.E_ac_ref_MPa,.6*descriptor.E_ac_ref_MPa,
              descriptor.E_base_MPa,descriptor.E_subgrade_MPa]
    fit_rows = paired(profiles,first,calibration[1:])
    test_rows = paired(profiles,origin,test)
    settings = [.025,.10,.40,1.]
    development = []
    for clock in settings:
        delta = {d:latent(frozen,first,d,rate_fit,temp_fit,reference,clock) for d in calibration[1:]}
        gain = loss_gain([row for row in fit_rows if row[0]==calibration[1]],delta)
        dev = compare([row for row in fit_rows if row[0]==origin],delta,'dev',gain)
        development.append(dict(clock=clock,gain=gain,rmse=np.sqrt(np.mean((dev.predicted_mm-dev.observed_mm)**2))))
    chosen = min(development,key=lambda row:row['rmse'])['clock']
    pd.DataFrame(development).to_csv(args.output/'development.csv',index=False)
    initial_days = (origin-first).days
    predictions, checkpoints = [], []
    for name, moduli, clock, tune in [
        ('Frozen Cell 235',reference,1.,False),
        ('Gain-tuned PINN',reference,1.,True),
        ('Gain + exposure-tuned PINN',reference,chosen,True),
        ('Direct stiffness sensitivity',direct,chosen,True),
        ('Slow hardening sensitivity',reference,.10,True),
    ]:
        delta_fit = {d:latent(frozen,first,d,rate_fit,temp_fit,moduli,clock) for d in calibration[1:]}
        gain = loss_gain(fit_rows,delta_fit) if tune else 1.
        # Convert the actual calibration-window weighted exposure to the test-rate clock.
        fit_daily = [[rate_fit*clock,temp_fit]]
        test_daily = [[rate_test*clock,temp_test]]
        fit_unit = daily_exposure(fit_daily,frozen['norm'])[0].sum()
        # Exact pre-origin history is passed below, so there is no integer rounding of exposure.
        delta_test = {}
        for date in test:
            case = dict(thickness_m=THICKNESS,stations=[dict(station=0,moduli_mpa=list(moduli),
              initial_mm=np.zeros_like(X),initial_normalized_exposure=float(initial_days*fit_unit),
              days=test_daily*(date-origin).days)])
            delta_test[date] = np.asarray(predict(frozen,case)['stations'][0]['profile_mm'])/clock
        predictions.append(compare(test_rows,delta_test,name,gain))
        checkpoints.append(dict(model=name, gain=gain, clock=clock, moduli_mpa=list(moduli),
                                historical_exposure=float(initial_days*fit_unit)))
    zeros = dict.fromkeys(test,np.zeros_like(X))
    predictions.append(compare(test_rows,zeros,'Persistence',0.))
    # Fit the field-only linear side trends using exactly the same early station pairs.
    dt = np.array([(row[0]-first).days/365.25 for row in fit_rows])
    observed_change = np.stack([row[3][2]-row[2][2] for row in fit_rows])
    beta = dt@observed_change/(dt@dt)
    extra = {side:{d:slope*(d-origin).days/365.25 for d in test}
             for side,slope in zip(('LLH','RLH'),beta)}
    predictions.append(compare(test_rows,zeros,'Field-only linear drift',0.,extra=extra))
    pred = pd.concat(predictions,ignore_index=True)
    pred.to_csv(args.output/'predictions.csv',index=False)
    side_means = pred.groupby(['model','date','side'],as_index=False)[['observed_mm','predicted_mm']].mean()
    visits = side_means.groupby(['model','date'],as_index=False)[['observed_mm','predicted_mm']].max()
    visits.to_csv(args.output/'visits.csv',index=False)
    scores = []
    counts = pred.query("model == 'Persistence'").groupby('date').size()
    full = counts[counts == counts.max()].index
    for subset, p in [('full visits', pred[pred.date.isin(full)]),('all visits',pred)]:
        for name,g in p.groupby('model'):
            error = g.predicted_mm-g.observed_mm
            visit = g.groupby(['date','side'])[['predicted_mm','observed_mm']].mean().groupby('date').max()
            e_visit = visit.predicted_mm-visit.observed_mm
            scores.append(dict(subset=subset, model=name, visits=len(visit),
                station_visits=len(g)//2,rut_rmse=np.sqrt(np.mean(error**2)),rut_mae=np.mean(abs(error)),
                rut_bias=error.mean(),visit_max_mean_rmse=np.sqrt(np.mean(e_visit**2)),
                profile_rmse=np.sqrt(g.profile_mse.mean())))
    scores = pd.DataFrame(scores)
    scores.to_csv(args.output/'scores.csv',index=False)
    (args.output/'calibration.json').write_text(json.dumps(dict(section=args.section,first=str(first.date()),
        origin=str(origin.date()),calibration=[str(d.date()) for d in calibration],test=[str(d.date()) for d in test],
        checkpoint=str(MODEL_SOURCE.relative_to(ROOT)),esal_per_pass=ESAL_PER_PASS,
        historical_forcing=[rate_fit,temp_fit,str(descriptor.origin_date.date())],
        future_forcing=[rate_test,temp_test,str(origin_forcing.origin_date.date())],
        settings=checkpoints),indent=2))
    print(scores.to_string(index=False))


if __name__ == '__main__':
    main()
