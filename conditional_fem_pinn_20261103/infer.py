"""Standalone checkpoint inference: no teachers, FEM solves or rut data loaded."""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
import torch
from pinn import Net,infer,FEATURES
from fem import wire
def predict(checkpoint,inputs):
 bundle=torch.load(checkpoint,map_location='cpu',weights_only=False)
 settings=bundle['settings'];net=Net(settings['feature_mean'],settings['feature_sd'],bundle['seed']);net.load_state_dict(bundle['state_dict']);net.eval()
 rows=[]
 for _,r in inputs.iterrows():
  x=np.linspace(-1.8,1.8,721)
  surface=infer(net,r,x,float(r.domain_width_m),float(r.domain_depth_m))
  scalar=wire(x,surface[:,1])*(r.assumed_N/1e6)**.4791*(r.assumed_T_F/100)**1.5606
  rows.append(dict(row_id=r.row_id,LLH_mm=scalar[0],RLH_mm=scalar[1],Y_mm=scalar[2]))
 return pd.DataFrame(rows)
def main():
 p=argparse.ArgumentParser();p.add_argument('checkpoint');p.add_argument('inputs');p.add_argument('output');a=p.parse_args()
 d=pd.read_csv(a.inputs);required=['row_id',*FEATURES,'assumed_N','assumed_T_F','domain_width_m','domain_depth_m']
 if set(d.columns)!=set(required):raise ValueError('Input schema must contain only '+','.join(required))
 output=Path(a.output)
 if output.exists():raise FileExistsError(output)
 predict(a.checkpoint,d).to_csv(output,index=False)
if __name__=='__main__':main()
