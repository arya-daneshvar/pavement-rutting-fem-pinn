"""Chronological and leave-section-out tests of a shared accumulation exponent."""
from argparse import ArgumentParser
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
TRANSFER = HERE.parent
sys.path.insert(0,str(TRANSFER))
from run import MODEL_SOURCE, FWD_SOURCE, X, acquire, compare, daily_exposure, forecast_forcing, loss_gain, paired
from predict import TEMPERATURES, register, response
from vt_fem.score import dose_response

COHORT = ['08_1053_CN1','30_8129_CN1','06_1253_CN1','27_6251_CN1','50_1002_CN1']
EXPONENTS = [.25,.50,.75,1.,1.25]
CONFIRMATION = ['16_1010_CN1','33_1001_CN1','35_1112_CN1','48_1122_CN1','87_1622_CN1']


def basis_for(section, refinement=False):
    if section == '50_1002_CN1':
        with np.load(TRANSFER/'vt_fem/fwd/vermont_response.npz') as data:
            return register(np.array([np.interp(X,data['x_m'],z) for z in data['same_hma']]))
    mesh = 'xz2' if refinement and section=='08_1053_CN1' else 'xz'
    with np.load(HERE/section/mesh/'response.npz') as data:
        return register(np.array([np.interp(X,data['x_m'],z) for z in data['profiles_mm']]))


def field_rate(model,basis,forcing):
    weights,_ = daily_exposure([forcing],model['norm'])
    return float(weights.sum()), weights[0]@basis/weights.sum()/model['surface_scale']


def visit_errors(rows):
    v = rows.groupby(['date','side'])[['observed_mm','predicted_mm']].mean().groupby('date').max()
    return v.predicted_mm-v.observed_mm


def main():
    cli = ArgumentParser(description=__doc__)
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument('--confirmation',action='store_true')
    modes.add_argument('--refinement-check',action='store_true')
    args = cli.parse_args()
    subfolder = 'confirmation' if args.confirmation else 'colorado_refinement' if args.refinement_check else '.'
    output = HERE/subfolder
    output.mkdir(exist_ok=True)
    fixed_q = fixed_gain = None
    if args.confirmation:
        previous = pd.read_csv(HERE/'development.csv')
        fixed_q = float(previous.groupby('exponent').visit_mse.mean().idxmin())
        gains = pd.read_csv(HERE/'local_gains.csv')
        fixed_gain = float(gains[gains.exponent==fixed_q].gain.median())
    old = json.loads(MODEL_SOURCE.read_text())
    source_moduli = pd.read_csv(FWD_SOURCE).query("lane == 'Inside'")[
        ['hma_20_mpa','ccpr_20_mpa','base_mpa','clay_mpa']].median().to_numpy()
    source_basis = response(old,np.tile(source_moduli,(3,1)),TEMPERATURES)
    models, forecasts, development, provenance = {}, {}, [], []
    for section in (CONFIRMATION if args.confirmation else COHORT):
        basis = basis_for(section,args.refinement_check)
        profiles,data = acquire(section)
        observed = sorted({d for d,_ in profiles})
        dates = [d for d in observed if d >= data.origin_date.min()]
        first,dev,origin = dates[:3]
        test = dates[3:]
        if len(test)<2:
            raise ValueError(f'Insufficient origin-eligible visits for {section}')
        cal_forcing = forecast_forcing(data,first)[:2]
        out_forcing = forecast_forcing(data,origin)[:2]
        f0,b0 = field_rate(old,basis,cal_forcing)
        f1,b1 = field_rate(old,basis,out_forcing)
        accumulated = f0*(origin-first).days
        cal_rows = paired(profiles,first,[dev,origin])
        test_rows = paired(profiles,origin,test)
        _, source0 = field_rate(old,source_basis,cal_forcing)
        _, source1 = field_rate(old,source_basis,out_forcing)
        groups = {}
        source_groups = {}
        forecasts[section] = {}
        for q in ([fixed_q,1.] if args.confirmation else EXPONENTS):
            changes = {d:b0*(f0*(d-first).days)**q for d in [dev,origin]}
            gain = loss_gain([row for row in cal_rows if row[0]==dev],changes)
            scored = compare([row for row in cal_rows if row[0]==origin],changes,'development',gain)
            development.append(dict(section=section,exponent=q, gain=gain,
                                    wheelpath_mse=np.mean((scored.predicted_mm-scored.observed_mm)**2),
                                    visit_mse=np.mean(visit_errors(scored)**2)))
            future = {d:b1*((accumulated+f1*(d-origin).days)**q-accumulated**q) for d in test}
            local_gain = loss_gain(cal_rows,changes)
            groups[q] = compare(test_rows,future,'power',local_gain)
            forecasts[section][q] = (test_rows,future,local_gain)
            source_fit = {d:source0*(f0*(d-first).days)**q for d in [dev,origin]}
            source_future = {d:source1*((accumulated+f1*(d-origin).days)**q-accumulated**q)
                             for d in test}
            source_groups[q] = compare(test_rows,source_future,'source geometry power',
                                       loss_gain(cal_rows,source_fit))
        hfit = {d:dose_response(old,basis,daily_exposure([cal_forcing]*(d-first).days,old['norm'])[0],1.)
                for d in [dev,origin]}
        hout = {d:dose_response(old,basis,daily_exposure([out_forcing]*(d-origin).days,old['norm'])[0],1.,accumulated)
                for d in test}
        groups['source hardening'] = compare(test_rows,hout,'source hardening',loss_gain(cal_rows,hfit))
        groups['persistence'] = compare(test_rows,dict.fromkeys(test,np.zeros_like(X)),'persistence',0.)
        dt = np.array([(row[0]-first).days/365.25 for row in cal_rows])
        side_delta = np.array([row[3][2]-row[2][2] for row in cal_rows])
        rates = dt@side_delta/(dt@dt)
        drift = {s:{d:r*(d-origin).days/365.25 for d in test} for s,r in zip(('LLH','RLH'),rates)}
        groups['field drift'] = compare(test_rows,dict.fromkeys(test,np.zeros_like(X)),'field drift',0.,extra=drift)
        models[section] = groups,source_groups
        provenance.append(dict(section=section,calibration=[str(d.date()) for d in [first,dev,origin]],
                               heldout=[str(d.date()) for d in test],fit_forcing=cal_forcing,forecast_forcing=out_forcing))
    dev = pd.DataFrame(development)
    dev.to_csv(output/'development.csv',index=False)
    local_gains = [dict(section=section,exponent=q,gain=case[2])
                   for section,cases in forecasts.items() for q,case in cases.items()]
    pd.DataFrame(local_gains).to_csv(output/'local_gains.csv',index=False)
    score_rows, predictions = [], []
    for section, (groups,source_groups) in models.items():
        other = dev[dev.section!=section]
        exponent = fixed_q if args.confirmation else other.groupby('exponent').visit_mse.mean().idxmin()
        test_rows,future,_ = forecasts[section][exponent]
        donor_gain = fixed_gain if args.confirmation else float(np.median(
            [fits[exponent][2] for key,fits in forecasts.items() if key != section]))
        pooled = compare(test_rows,future,'cross-section gain',donor_gain)
        for name,g in [('shared power',groups[exponent]),('cross-section gain',pooled),('linear dose',groups[1.]),
                       ('source geometry power',source_groups[exponent]),*
                       [(m,groups[m]) for m in ['source hardening','persistence','field drift']]]:
            err = g.predicted_mm-g.observed_mm
            score_rows.append(dict(section=section,model=name,visits=g.date.nunique(),
                 station_visits=len(g)//2,exponent=exponent if name in ('shared power','cross-section gain','source geometry power') else np.nan,
                 wheelpath_mse=np.mean(err**2),section_rut_mse=np.mean(visit_errors(g)**2),
                 profile_mse=g.profile_mse.mean(),bias=err.mean()))
            predictions.append(g.assign(section=section,model=name))
    score = pd.DataFrame(score_rows)
    score.to_csv(output/'section_scores.csv',index=False)
    pd.concat(predictions,ignore_index=True).to_csv(output/'predictions.csv',index=False)
    summary = score.groupby('model')[['wheelpath_mse','section_rut_mse','profile_mse']].mean().pow(.5)
    summary.columns = ['wheelpath_rmse','section_rut_rmse','profile_rmse']
    summary.to_csv(output/'summary.csv')
    (output/'split.json').write_text(json.dumps(provenance,indent=2))
    print(summary.to_string())


if __name__ == '__main__':
    main()
