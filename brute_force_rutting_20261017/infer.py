"""Run the saved unanchored model on pavement scenarios, without outcome columns."""
from pathlib import Path
import argparse
import joblib
import numpy as np
import pandas as pd
# Encoder import also permits replay of bundles written by search.py as a script.
from search import Encoder,Deep,predict

def main():
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--model',type=Path,default=Path(__file__).with_name('run_001')/'predictor.joblib');a=p.parse_args()
    b=joblib.load(a.model);d=pd.read_csv(a.input);missing=set(b['features'])-set(d.columns)
    if missing:raise ValueError('Missing feature columns: '+', '.join(sorted(missing)))
    if len(d)==0:raise ValueError('Input has no rows')
    # Strict allowlist is applied inside each encoder; no rut-history column is read.
    d['predicted_rut_mm']=np.mean([predict(m,d) for m in b['models']],axis=0)
    if not np.isfinite(d.predicted_rut_mm).all():raise ValueError('Nonfinite prediction')
    d.to_csv(a.output,index=False);print('Predicted',len(d),'scenarios')
if __name__=='__main__':main()
