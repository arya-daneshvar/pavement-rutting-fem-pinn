"""Measure the part of observed transverse change inaccessible to symmetric FEM."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import pandas as pd

from score import acquire, paired, register, X
from predict import WIDTH

HERE = Path(__file__).resolve().parent


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('directory',type=Path,nargs='?',default=HERE)
    directory = cli.parse_args().directory
    plan = json.loads((directory/'split.json').read_text())
    rows = []
    for case in plan:
        section = case['section']
        profiles,_ = acquire(section)
        origin = pd.Timestamp(case['calibration'][-1])
        test = list(map(pd.Timestamp,case['heldout']))
        x = X-WIDTH/2
        for date,station,(x0,z0,_),(x1,z1,_) in paired(profiles,origin,test):
            change = register(np.interp(x,x1,z1)-np.interp(x,x0,z0))
            odd = (change-change[::-1])/2
            even = (change+change[::-1])/2
            rows.append(dict(section=section,date=date,station=station,
                             odd_mse=np.mean(odd**2),even_mse=np.mean(even**2)))
    raw = pd.DataFrame(rows)
    data = raw.groupby('section').agg(station_visits=('station','size'),
                                     odd_mse=('odd_mse','mean'),even_mse=('even_mse','mean'))
    data['odd_fraction'] = data.odd_mse/(data.odd_mse+data.even_mse)
    data.to_csv(directory/'profile_symmetry.csv')
    print(data.to_string())


if __name__ == '__main__':
    main()
