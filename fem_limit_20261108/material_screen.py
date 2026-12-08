"""Passive mixture recoverability screen. No rut-profile labels or plastic fitting."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd
from scipy.optimize import nnls, minimize

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE = ROOT/'fem_validation_29_AA01_CN2_201804_202212/ASPHALT_DYNAMIC_TESTS_LINKED.csv'
TAU = np.logspace(-9, 9, 19)

def design(frame, shift):
    dt = frame.TEST_TEMPERATURE.to_numpy(float)-20.
    loga = -shift[0]*dt/(shift[1]+dt)
    w = 2*np.pi*frame.TEST_FREQUENCY.to_numpy(float)*10**loga
    v = 1j*w[:, None]*TAU
    return np.column_stack([np.ones(len(w)), v/(1+v)])

def measured(frame):
    return frame.modulus_MPa.to_numpy(float)*np.exp(1j*np.deg2rad(frame.DYNAMIC_MODULUS_PHASE_ANGLE.to_numpy(float)))

def fit(frame):
    target = measured(frame)
    scale = abs(target)
    def solve(shift):
        a = design(frame, shift)/scale[:, None]
        b = target/scale
        coef, residual = nnls(np.vstack([a.real, a.imag]), np.r_[b.real, b.imag], maxiter=2000)
        return residual**2/len(frame), coef
    # Fixed two starts; both retained, no held-out outcome participates.
    fits = []
    for start in [(12., 100.), (20., 150.)]:
        opt = minimize(lambda s: solve(s)[0], start, method='L-BFGS-B', bounds=[(1.,40.),(30.,300.)], options={'maxfun':200,'ftol':1e-11})
        loss, coef = solve(opt.x)
        fits.append((loss, opt, coef))
    loss, opt, coef = min(fits, key=lambda x:x[0])
    return dict(shift=opt.x.tolist(), E_MPa=coef.tolist(), tau_s=TAU.tolist(), training_loss=float(loss), optimizer_success=bool(opt.success), optimizer_message=str(opt.message), starts=[dict(loss=float(l),success=bool(o.success),nfev=int(o.nfev),message=str(o.message)) for l,o,c in fits])

def predict(model, frame):
    return design(frame, model['shift'])@np.asarray(model['E_MPa'])

def diagnostics(actual, prediction):
    relative = np.abs(abs(prediction)/abs(actual)-1)
    phase = np.abs(np.angle(prediction,deg=True)-np.angle(actual,deg=True))
    return dict(n=len(actual), median_modulus_relative_error=float(np.median(relative)), max_modulus_relative_error=float(relative.max()), phase_MAE_deg=float(phase.mean()), complex_relative_RMSE=float(np.sqrt(np.mean(abs(prediction-actual)**2/abs(actual)**2))), screening_pass=bool(np.median(relative)<=.2 and phase.mean()<=5.))

def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--qualified-only',action='store_true')
    args=parser.parse_args()
    out = HERE/('material_002_status_E' if args.qualified_only else 'material_001')
    out.mkdir(exist_ok=False)
    frame = pd.read_csv(SOURCE)
    assert len(frame)==108 and (frame.TEST_FREQUENCY>0).all()
    original_rows=len(frame)
    if args.qualified_only:
        selected=frame[['RECORD_STATUS','RECORD_STATUS_link','RECORD_STATUS_master']].eq('E').all(axis=1)
        frame.loc[~selected].to_csv(out/'EXCLUDED_INCOMPLETE_QC.csv',index=False)
        frame=frame.loc[selected].copy()
    assert (frame.modulus_MPa>0).all()
    models, scores, predictions = {}, [], []
    for layer, data in frame.groupby('LAYER_NO'):
        model = fit(data)
        models[str(layer)] = model
        scores.append(dict(layer=int(layer),split='all_data_fit',heldout='none',**diagnostics(measured(data),predict(model,data))))
        specimens = sorted(data.TST_ID.unique())
        if len(specimens)>1:
            folds=[('whole_specimen',str(s),data.TST_ID.ne(s)) for s in specimens]
        else:
            bins=np.argmin(abs(data.TEST_TEMPERATURE.to_numpy()[:,None]-np.array([5,20,45])[None,:]),axis=1)
            folds=[('within_specimen_temperature_block',str(t),bins!=i) for i,t in enumerate([5,20,45])]
        for kind, name, mask in folds:
            training, testing = data.loc[mask], data.loc[~mask]
            m = fit(training)
            pred = predict(m,testing)
            row=dict(layer=int(layer),split=kind,heldout=name,optimizer_success=m['optimizer_success'],**diagnostics(measured(testing),pred))
            scores.append(row)
            models[f'{layer}_{kind}_{name}']=m
            for (_,r), value in zip(testing.iterrows(),pred):
                predictions.append(dict(layer=int(layer),split=kind,heldout=name,TST_ID=int(r.TST_ID),temperature_C=float(r.TEST_TEMPERATURE),frequency_Hz=float(r.TEST_FREQUENCY),measured_modulus_MPa=float(r.modulus_MPa),predicted_modulus_MPa=float(abs(value)),measured_phase_deg=float(r.DYNAMIC_MODULUS_PHASE_ANGLE),predicted_phase_deg=float(np.angle(value,deg=True))))
            print(json.dumps(row),flush=True)
    pd.DataFrame(scores).to_csv(out/'SCORES.csv',index=False)
    pd.DataFrame(predictions).to_csv(out/'HELDOUT_PREDICTIONS.csv',index=False)
    (out/'MODELS.json').write_text(json.dumps(models,indent=2))
    verification = dict(nonnegative_coefficients=all(min(m['E_MPa'])>=0 for m in models.values()),positive_relaxation_times=bool((TAU>0).all()),source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),source_rows=original_rows,fit_rows=len(frame),status_E_only=args.qualified_only,layer5_has_no_linked_tests=True,permanent_law_identified=False,field_validation=False,profile_elevations_read=0)
    # A positive relaxation spectrum is passive. Its stress at fixed strain
    # decreases monotonically; it has no irreversible deformation state.
    t=np.r_[0.,np.logspace(-10,12,1000)]
    for m in models.values():
        e=np.asarray(m['E_MPa']);g=e[0]+np.exp(-t[:,None]/TAU)@e[1:]
        assert np.all(g>=0) and np.all(np.diff(g)<=1e-9*max(g.max(),1.))
    verification['nonnegative_monotone_relaxation']=True
    (out/'VERIFICATION.json').write_text(json.dumps(verification,indent=2))

if __name__=='__main__':
    main()
