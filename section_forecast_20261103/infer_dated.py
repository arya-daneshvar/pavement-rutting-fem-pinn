"""Replay the selected dated-material checkpoint on an explicit feature CSV."""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
import joblib
H=Path(__file__).resolve().parent
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input_csv',type=Path);parser.add_argument('output_csv',type=Path)
    args=parser.parse_args()
    if args.output_csv.exists():raise FileExistsError(args.output_csv)
    decision=json.loads((H/'dated_run_001/DECISION.json').read_text())
    name=decision['selected_candidate'];b=joblib.load(H/'dated_run_001'/(name+'.joblib'))
    d=pd.read_csv(args.input_csv)
    missing=set(b['features'])-set(d.columns)
    if missing:raise ValueError('Missing feature columns: '+str(sorted(missing)))
    x=d[b['features']].apply(pd.to_numeric,errors='raise')
    if not x.forecast_age_years.between(2,20).all():raise ValueError('Model scope is ages 2–20 years')
    if not x.historical_annual_kesal.gt(0).all():raise ValueError('Positive historical traffic required')
    if not x.dated_core_thickness_native.gt(0).all():raise ValueError('Positive dated core thickness required')
    pred=np.mean([np.maximum(0,m.predict(x)) for m in b['models']],axis=0)
    pd.DataFrame({'input_row':np.arange(len(x)),'predicted_wire_rut_mm':pred,'model':name,'qualification':'failed provisional accuracy; origin release availability unverified'}).to_csv(args.output_csv,index=False)
    print('Saved',len(x),'conditional retrospective predictions to',args.output_csv)
if __name__=='__main__':main()
