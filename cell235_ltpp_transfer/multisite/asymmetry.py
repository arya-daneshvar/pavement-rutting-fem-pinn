"""Exploratory early-survey test of unequal wheelpath exposure."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from score import (acquire,basis_for,compare,field_rate,forecast_forcing,paired,visit_errors,
                   HERE,MODEL_SOURCE,X)
from predict import WIDTH, register

Q = .25


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('directory',type=Path,nargs='?',default=HERE)
    directory = cli.parse_args().directory
    old = json.loads(MODEL_SOURCE.read_text())
    plan = json.loads((directory/'split.json').read_text())
    donor = pd.read_csv(HERE/'local_gains.csv').query('exponent == @Q')
    data = []
    summary = []
    lateral = np.tanh((X-WIDTH/2)/.20)
    for case in plan:
        section = case['section']
        profiles,features = acquire(section)
        first,dev,origin = map(pd.Timestamp,case['calibration'])
        test = list(map(pd.Timestamp,case['heldout']))
        early = paired(profiles,first,[dev,origin])
        held = paired(profiles,origin,test)
        b = basis_for(section)
        f0,b0 = field_rate(old,b,forecast_forcing(features,first)[:2])
        f1,b1 = field_rate(old,b,forecast_forcing(features,origin)[:2])
        start = f0*(origin-first).days
        calibration_dose = {d:(f0*(d-first).days)**Q for d in [dev,origin]}
        test_dose = {d:(start+f1*(d-origin).days)**Q-start**Q for d in test}
        donor_gain = float(donor[donor.section!=section].gain.median())
        for name, asymmetric in [('single gain',False),('unequal side gains',True)]:
            def responses(doses,basis,parameters):
                log_scale = parameters[0]
                tilt = parameters[1] if asymmetric else 0.
                shape = register(basis*np.exp(tilt*lateral))
                return {d:shape*dose*np.exp(log_scale) for d,dose in doses.items()}
            def residual(logp):
                pred = compare(early,responses(calibration_dose,b0,logp),name,1.)
                error = (pred.predicted_mm-pred.observed_mm).to_numpy()
                # Weakly regularize the common amplitude towards donor sites
                # and the ratio towards equal exposure.
                return np.r_[error/np.sqrt(len(error)),.25*(logp-log_prior)]
            log_prior = np.array([np.log(max(donor_gain,1e-4)),0.]) if asymmetric else np.array([np.log(max(donor_gain,1e-4))])
            lower,upper = ([-12.,-.55],[4.,.55]) if asymmetric else ([-12.],[4.])
            pars = least_squares(residual,log_prior,bounds=(lower,upper),diff_step=.001).x
            pred = compare(held,responses(test_dose,b1,pars),name,1.)
            summary.append(dict(section=section,model=name,n=pred.date.nunique(),
                section_rut_mse=np.mean(visit_errors(pred)**2),
                wheelpath_mse=np.mean((pred.predicted_mm-pred.observed_mm)**2),
                profile_mse=pred.profile_mse.mean(),right_left_gain_ratio=np.exp(2*pars[1]) if asymmetric else 1.))
            data.append(pred.assign(section=section))
    scores = pd.DataFrame(summary)
    scores.to_csv(directory/'asymmetry_scores.csv',index=False)
    pd.concat(data,ignore_index=True).to_csv(directory/'asymmetry_predictions.csv',index=False)
    print(scores.groupby('model')[['section_rut_mse','wheelpath_mse','profile_mse']].mean().pow(.5))


if __name__ == '__main__':
    main()
