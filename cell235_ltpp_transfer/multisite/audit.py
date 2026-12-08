"""Verify held-out alignment and summarize paired section-level differences."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def audit(directory):
    p = pd.read_csv(directory/'predictions.csv')
    s = pd.read_csv(directory/'section_scores.csv')
    splits = json.loads((directory/'split.json').read_text())
    for item in splits:
        assert max(item['calibration']) < min(item['heldout'])
        rows = p[p.section == item['section']]
        ref = rows[rows.model=='persistence'].set_index(['date','station','side'])
        assert set(ref.index.get_level_values('date')) == set(item['heldout'])
        assert ref.index.is_unique
        for model,g in rows.groupby('model'):
            g = g.set_index(ref.index.names)
            assert g.observed_mm.equals(ref.observed_mm)
            assert np.isfinite(g.predicted_mm).all()
    g = s.pivot(index='section',columns='model',values='section_rut_mse')
    n = len(g)
    ix = np.random.default_rng(235).integers(0,n,(20000,n))
    reference = g.persistence.to_numpy()
    results = []
    for model in g.columns:
        if model=='persistence':
            continue
        model_mse = g[model].to_numpy()
        difference = np.sqrt(model_mse[ix].mean(1))-np.sqrt(reference[ix].mean(1))
        results.append(dict(model=model,section_wins=int((model_mse<reference-1e-8).sum()),
                            sections=n,delta_rmse=np.sqrt(model_mse.mean())-np.sqrt(reference.mean()),
                            low=np.quantile(difference,.025),high=np.quantile(difference,.975)))
    table = pd.DataFrame(results)
    table.to_csv(directory/'paired_section_differences.csv',index=False)
    print(table.to_string(index=False))


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('directory',type=Path,nargs='?',default=HERE)
    audit(cli.parse_args().directory)
