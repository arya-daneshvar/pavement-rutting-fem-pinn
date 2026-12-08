"""Fit section-specific FEM response gains on early Vermont visits only."""
from argparse import ArgumentParser
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from run import (MODEL_SOURCE, X, acquire, compare, daily_exposure, forecast_forcing,
                 loss_gain, paired)
from predict import register


def climate_before(origin):
    source = (HERE.parents[1]/'fem_validation_20261013/extracts/SEASONAL_MONITORING_MRCTEMP'
              /'SMP_MRCTEMP_AUTO_DAY_STATS.csv')
    raw = pd.read_csv(source)
    raw['day'] = pd.to_datetime(raw.SMP_DATE,format='%m/%d/%y %H:%M:%S')
    known = raw[(raw.day < origin) & raw.THERM_NO.isin([1,2,3]) &
                (raw.NO_TEMP_HOUR >= 18) & (raw.RECORD_STATUS=='E')]
    daily = known.groupby('day').AVG_DAY_TEMPERATURE.mean()
    months = daily.groupby(daily.index.month).agg(['median','size'])
    return months[months['size']>=10]['median'].to_dict()


def daily_weights(model, start, end, forcing, clock, climate):
    dates = pd.date_range(start,end,inclusive='left')
    days = [[forcing[0]*clock,climate.get(d.month,forcing[1])] for d in dates]
    return daily_exposure(days,model['norm'])[0]


def dose_response(model, basis, weights, clock, start=0., linear=False):
    exposure = weights.sum(axis=1)
    progress = start+np.cumsum(exposure)-.5*exposure
    if linear:
        rates = np.ones(len(weights))
    else:
        a,b = model['rate']
        net = model['correction']['network']
        def adjust(h):
            hidden = np.tanh(h[:,None] @ np.asarray(net['0.weight']).T + net['0.bias'])
            return (hidden @ np.asarray(net['2.weight']).T)[:,0]
        rates = a*np.exp(-b*progress+.4*(adjust(progress)-adjust(np.array([model['first_progress']]))[0]))
    return (rates @ weights @ basis)/(clock*model['surface_scale'])


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--output',type=Path,default=HERE)
    args = cli.parse_args()
    profiles,data = acquire('50_1002_CN1')
    dates = sorted({d for d,_ in profiles})
    first,development,origin = dates[:3]
    holdout = dates[3:]
    old = json.loads(MODEL_SOURCE.read_text())
    forcing_fit = forecast_forcing(data,first)[:2]
    climate_fit, climate_test = climate_before(first), climate_before(origin)
    forcing_test = forecast_forcing(data,origin)[:2]
    fit_rows = paired(profiles,first,[development,origin])
    test_rows = paired(profiles,origin,holdout)
    with np.load(args.output/'vermont_response.npz') as data:
        bases = {label:register(np.array([np.interp(X,data['x_m'],z) for z in data[label]]))
                 for label in ('same_hma','same_hma_refined','soft_lower','soft_lower_refined')}
    development_scores, calibration, predictions = [], [], []
    for name, seasonal in [('same_hma',False),('soft_lower',False),('same_hma',True)]:
        case_name = f'{name} seasonal' if seasonal else name
        fit_climate = climate_fit if seasonal else {}
        test_climate = climate_test if seasonal else {}
        def fit_weights(date,clock):
            return daily_weights(old,first,date,forcing_fit,clock,fit_climate)
        basis = bases[name]
        refined = bases[f'{name}_refined']
        errors = np.linalg.norm(basis-refined,axis=1)/np.linalg.norm(refined,axis=1)
        print(name,'relative longitudinal refinement errors',errors)
        dev = []
        for clock in (.025,.1,.4,1.):
            p = {date:dose_response(old,basis,fit_weights(date,clock),clock)
                 for date in (development,origin)}
            gain = loss_gain([row for row in fit_rows if row[0]==development],p)
            scored = compare([row for row in fit_rows if row[0]==origin],p,'development',gain)
            dev.append(dict(basis=case_name,clock=clock, gain=gain,
                            rmse=np.sqrt(np.mean((scored.predicted_mm-scored.observed_mm)**2))))
        development_scores.extend(dev)
        best = min(dev,key=lambda row:row['rmse'])['clock']
        for variant,clock,linear in [('source hardening',1.,False),('tuned hardening',best,False),
                                     ('linear dose',1.,True)]:
            label = f'{case_name} / {variant}'
            fit = {date:dose_response(old,basis,fit_weights(date,clock),clock,linear=linear)
                   for date in (development,origin)}
            gain = loss_gain(fit_rows,fit)
            start = fit_weights(origin,clock).sum()
            pred = {date:dose_response(old,basis,daily_weights(old,origin,date,forcing_test,clock,test_climate),clock,start,linear)
                    for date in holdout}
            predictions.append(compare(test_rows,pred,label,gain))
            calibration.append(dict(model=label,gain=gain,clock=clock,fit_exposure=start,
                                    relative_mesh_delta=errors.tolist()))
    predictions.append(compare(test_rows,dict.fromkeys(holdout,np.zeros_like(X)),'Persistence',0.))
    combined = pd.concat(predictions,ignore_index=True)
    combined.to_csv(args.output/'predictions.csv',index=False)
    visits = combined.groupby(['date','side','model'],as_index=False)[['observed_mm','predicted_mm']].mean()
    visits = visits.groupby(['date','model'],as_index=False)[['observed_mm','predicted_mm']].max()
    visits.to_csv(args.output/'visits.csv',index=False)
    scores = []
    for label,group in combined.groupby('model'):
        error = group.predicted_mm-group.observed_mm
        v = visits[visits.model==label]
        scores.append(dict(model=label,visits=len(v),station_visits=len(group)//2,
                           rut_rmse=np.sqrt(np.mean(error**2)),rut_bias=np.mean(error),
                           visit_max_mean_rmse=np.sqrt(np.mean((v.predicted_mm-v.observed_mm)**2)),
                           profile_rmse=np.sqrt(group.profile_mse.mean())))
    scores = pd.DataFrame(scores)
    scores.to_csv(args.output/'scores.csv',index=False)
    pd.DataFrame(development_scores).to_csv(args.output/'development.csv',index=False)
    (args.output/'calibration.json').write_text(json.dumps(calibration,indent=2))
    (args.output/'temperature_climatology.json').write_text(json.dumps(dict(calibration=climate_fit,forecast=climate_test),indent=2))
    print(scores.to_string(index=False))


if __name__ == '__main__':
    main()
