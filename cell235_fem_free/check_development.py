"""Chronological development split for the accumulation-law variants."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from predict import X, exposure, register, response, rut
from train import ARCHIVE, CUTOFF, fit_models, paired

HERE = Path(__file__).resolve().parent
ORIGIN = pd.Timestamp('2018-06-07')


def main():
    source = pd.read_csv(ARCHIVE/'full_timeline_profiles.csv', parse_dates=['day'])
    source = source[source.model == 'Persistence']
    records = [dict(day=d, station=s, z=g.sort_values('x_m').actual_mm.to_numpy())
               for (d,s), g in source.groupby(['day','station'])]
    dates = pd.DatetimeIndex(sorted(source.day.unique()))
    daily = pd.read_csv(ARCHIVE/'daily_forcing.csv', parse_dates=['day']).set_index('day')
    indices = daily.index.get_indexer(dates)-1
    # The normalization also has to be known on the forecast origin.
    weights = exposure(daily.passes.to_numpy(), daily.temp_c.to_numpy(), 1.)
    weights /= weights[:indices[dates.get_loc(ORIGIN)]+1].sum()
    fit, forecast = paired(records, dates, ORIGIN)
    bank = np.load(ARCHIVE/'truck_kernels.npz')
    moduli = pd.read_csv(ARCHIVE/'fwd_moduli.csv').query("lane == 'Inside'").set_index('station')
    e = moduli.loc[bank['station'], ['hma_20_mpa','ccpr_20_mpa','base_mpa','clay_mpa']].to_numpy()
    k = register(np.array([np.interp(X, bank['x_m'], z)
                          for z in bank['elevation_mm'].reshape(-1,len(bank['x_m']))]))
    scale = np.sqrt(np.mean(k**2))
    checkpoint = json.loads((HERE/'model.json').read_text())
    base = response(checkpoint, np.repeat(e,3,axis=0), np.tile(bank['temperatures_c'],len(e)))
    original, _, _, _ = fit_models(k.reshape(len(e),3,-1)/scale, weights, indices, fit)
    emulated, _, _, _ = fit_models(base.reshape(len(e),3,-1)/scale, weights, indices, fit)
    models = dict(original, **{'FEM-free hardening': emulated['FEM hardening'],
                              'FEM-free neural': emulated['FEM neural']})
    rows = []
    for d0,d,s,rec,anchor in forecast:
        if dates[d] != CUTOFF:
            continue
        for label, trajectory in models.items():
            z = anchor['z']+trajectory[d,s]-trajectory[d0,s]
            rows.append(dict(station=rec['station'], model=label,
                             profile_mse=np.mean((z-rec['z'])**2),
                             rut_mse=np.mean((np.array(rut(z))-rut(rec['z']))**2)))
    result = pd.DataFrame(rows)
    result.to_csv(HERE/'development_scores.csv', index=False)
    print(result.groupby('model')[['profile_mse','rut_mse']].mean().pow(.5).to_string())


if __name__ == '__main__':
    main()
