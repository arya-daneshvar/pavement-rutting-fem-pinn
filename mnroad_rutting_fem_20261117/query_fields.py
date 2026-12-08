"""Query the frozen conditional FEM at any supported historical date/points.

No refitting, rut-outcome reads or new FE factorizations. The saved temperature
bases are actual FE solutions; their linear superposition carries the state.
"""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
import pandas as pd
import fem_contact_physical as fem
from fem_contact import elasticity
from forcing import weights
P=Path(__file__).resolve().parent

def main():
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--section',required=True);parser.add_argument('--date',required=True);parser.add_argument('--points',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--model',choices=['model_001','model_002'],default='model_002');args=parser.parse_args();M=P/args.model
 freeze=json.loads((M/'FREEZE.json').read_text())
 for name in [args.model+'/PARAMETERS.csv','inputs/materials.json','inputs/forcing_daily.csv','inputs/evaluation_schedule.csv']:
  if hashlib.sha256((P/name).read_bytes()).hexdigest()!=freeze['files'][name]:raise RuntimeError('frozen inputs changed')
 cfg=next(c for c in json.loads((P/'inputs/materials.json').read_text()) if c['section']==args.section);date=pd.Timestamp(args.date)
 if date>=pd.Timestamp(cfg['censor_date']):raise ValueError('date crosses the recorded intervention boundary')
 schedule=pd.read_csv(P/'inputs/evaluation_schedule.csv',parse_dates=['date'])
 if args.model=='model_002' and date>schedule[schedule.section==args.section].date.max():raise ValueError('date exceeds the declared strain-screening exposure horizon')
 selection=json.loads((P/'NUMERICAL_SELECTION.json').read_text());m=fem.Mesh(cfg,selection['level'],selection['extent']);forcing,W,audit=weights(cfg,10.,False)
 idx=forcing.index[forcing.date==date]
 if len(idx)!=1:raise ValueError('date is outside saved recorded-exposure forcing')
 params=pd.read_csv(M/'PARAMETERS.csv').set_index('section');coeffs=W[idx[0]]*float(params.loc[args.section,'primary_c'])
 points=pd.read_csv(args.points);pts=points[['x_m','z_m']].to_numpy()
 if not np.isfinite(pts).all() or (abs(pts[:,0])>selection['extent']/2).any() or ((pts[:,1]<0)|(pts[:,1]>selection['extent'])).any():raise ValueError('points must be finite and within the mathematical FE box')
 disp=np.zeros((len(pts),2));strain=np.zeros((len(pts),4));ep=np.zeros((len(pts),4))
 for T,a in zip(cfg['E_temperatures_c'],coeffs):
  path=M/'kernels'/f'{args.section}_T{T:g}.npz'
  key=str(path.resolve().relative_to(P))
  if hashlib.sha256(path.read_bytes()).hexdigest()!=freeze['files'][key]:raise RuntimeError('basis changed')
  data=np.load(path);u=fem.State(data['permanent_hi'],data['permanent_lo']);load=fem.State(data['loaded_hi'],data['loaded_lo'])
  d,e,ids=m.query(u,pts);_,elastic,_=m.query(load,pts);disp+=a*d;strain+=a*e;ep[:,1]-=a*np.maximum(-elastic[:,1],0)*m.hma[ids]
 Ehma=np.exp(np.interp(21.1,cfg['E_temperatures_c'],np.log(cfg['E_hma_pa'])))
 E=np.array([Ehma if l['type']=='hma' else cfg['unbound'][l['type']]['E_pa'] for l in cfg['layers']]);nu=np.array([.4 if l['type']=='subgrade' else .35 for l in cfg['layers']]);C=elasticity(E,nu)[m.layer[ids]];stress=np.einsum('nij,nj->ni',C,strain-ep)
 for j,name in enumerate(['u_x_m','u_z_m']):points[name]=disp[:,j]
 for j,name in enumerate(['epsilon_xx','epsilon_zz','epsilon_yy','gamma_xz']):points[name]=strain[:,j]
 points['permanent_epsilon_zz']=ep[:,1]
 for j,name in enumerate(['sigma_xx_pa','sigma_zz_pa','sigma_yy_pa','tau_xz_pa']):points[name]=stress[:,j]
 points['source_layer_id']=[cfg['layers'][k]['layer_id'] for k in m.layer[ids]];points['section']=args.section;points['date']=args.date;points['scope']='unloaded conditional zero-state FEM; residual stresses diagnostic and not spatially qualified; scalar offset is not a full-profile initial state'
 args.output.parent.mkdir(parents=True,exist_ok=True);points.to_csv(args.output,index=False);print(args.output)

if __name__=='__main__':main()
