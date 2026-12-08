"""Score FEM-free axle waveforms on recorded dates withheld from training."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent/'mnroad_cell235_dynamic_20261205'/'final_results'


def design(temperature, physics):
    t = (np.asarray(temperature)-15)/15
    if physics:
        # Thermal coordinates mirror the two bound-layer constitutive slopes.
        return np.column_stack((np.ones(t.size), np.exp(-1.05*t), np.exp(-.564*t)))
    return np.column_stack((np.ones(t.size), t, np.tanh(t)))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--extra-grid', type=Path)
    parser.add_argument('--output', type=Path, default=HERE)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    inventory = pd.read_csv(ARCHIVE/'pass_inventory.csv').groupby('date').first()
    training = inventory[inventory.split == 'calibration']
    bank = np.load(ARCHIVE/'sensor_kernels.npz')
    temperature = training.temp_c.to_numpy()
    y = np.stack([bank[day] for day in training.index])
    if args.extra_grid:
        files = sorted(args.extra_grid.glob('*.npz'))
        if len(files) != 5:
            raise ValueError(f'Expected five offline temperature cases, found {len(files)}')
        for path in files:
            with np.load(path) as case:
                temperature = np.append(temperature, case['temperature_c'])
                y = np.concatenate((y, case['kernels'][None]))
    wave = pd.read_csv(ARCHIVE/'waveforms.csv.gz')
    gains = pd.read_csv(ARCHIVE/'channel_gains.csv', index_col=0).iloc[:, 0]
    rows, teacher_rows = [], []
    for physics in (False, True):
        x = design(temperature, physics)
        targets = y.reshape(len(y),-1)
        if args.extra_grid:
            scores = {}
            for ridge in (1e-8, 1e-6, 1e-4, .002, .02):
                errors = []
                for i in range(len(x)):
                    keep = np.arange(len(x)) != i
                    train_x = x[keep]
                    coefs = np.linalg.solve(train_x.T@train_x + np.diag([0.,ridge,ridge]),
                                            train_x.T@targets[keep])
                    errors.append(np.linalg.norm(x[i]@coefs-targets[i])/np.linalg.norm(targets[i]))
                scores[ridge] = np.mean(errors)
            ridge = min(scores, key=scores.get)
        else:
            ridge = .02
        coef = np.linalg.solve(x.T@x + np.diag([0.,ridge,ridge]), x.T@targets)
        if args.extra_grid:
            name = 'thermal' if physics else 'supervised'
            np.savez_compressed(args.output/f'transient_{name}.npz', coefficients=coef.reshape(3,*y.shape[1:]),
                                ridge=ridge, chainage_m=bank['chainage_m'], axles_m=bank['axles_m'],
                                sensor_ids=bank['sensor_ids'])
        for day, case in inventory[inventory.split == 'holdout'].iterrows():
            samples = wave[wave.date == day]
            response = (design([inventory.loc[day,'temp_c']], physics) @ coef).reshape(y.shape[1:])
            teacher = bank[day]
            for i, sensor in enumerate(bank['sensor_ids']):
                error = np.linalg.norm(response[i]-teacher[i])/np.linalg.norm(teacher[i])
                teacher_rows.append(dict(physics=physics, date=day, sensor=sensor,
                                         teacher_relative_l2=error,
                                         timed_passes=samples.file.nunique()))
                for name, g in samples[samples.sensor == sensor].groupby('file'):
                    distance = g.distance_m.to_numpy()
                    prediction = sum(np.interp(distance-a, bank['chainage_m'], v, left=0, right=0)
                                     for a,v in zip(bank['axles_m'], response[i]))
                    obs = g.measured_raw.to_numpy()
                    rows.append(dict(physics=physics, date=day, file=name, sensor=sensor,
                        teacher_relative_l2=error,
                        surrogate_field_nrmse=np.linalg.norm(gains[sensor]*prediction-obs)/np.linalg.norm(obs),
                        fem_field_nrmse=np.linalg.norm(g.predicted_raw-obs)/np.linalg.norm(obs)))
    pd.DataFrame(teacher_rows).to_csv(args.output/'transient_teacher_holdout.csv', index=False)
    result = pd.DataFrame(rows)
    result.to_csv(args.output/'transient_date_holdout.csv', index=False)
    print(result.groupby(['physics','sensor'])[
        ['teacher_relative_l2','surrogate_field_nrmse','fem_field_nrmse']].median().to_string())


if __name__ == '__main__':
    main()
