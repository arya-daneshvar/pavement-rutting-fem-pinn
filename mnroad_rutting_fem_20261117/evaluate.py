"""Score only after coefficient/prediction freeze; no fit or model selection."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
P=Path(__file__).resolve().parent;M=P/'model_001'

def metrics(a):
 e=a.y_pred_mm.to_numpy()-a.y_mm.to_numpy()
 return dict(n=len(a),MAE_mm=float(np.mean(abs(e))),RMSE_mm=float(np.sqrt(np.mean(e*e))),bias_mm=float(e.mean()),max_abs_error_mm=float(max(abs(e))))

def main():
 freeze=json.loads((M/'FREEZE.json').read_text())
 for name,digest in freeze['files'].items():
  if hashlib.sha256((P/name).read_bytes()).hexdigest()!=digest:raise ValueError('freeze changed: '+name)
 out=P/'evaluation_001';out.mkdir(exist_ok=True)
 truth=pd.concat([pd.read_csv(P/'inputs/calibration_surveys.csv'),pd.read_csv(P/'inputs/evaluation_depths_RESERVED.csv')]);pred=pd.read_csv(M/'PREDICTIONS_FROZEN.csv')
 paired=pred.merge(truth[['section','date','y_mm','left_mm','right_mm','station_std_max_mm']],on=['section','date'],validate='many_to_one');paired['error_mm']=paired.y_pred_mm-paired.y_mm;paired.to_csv(out/'PAIRED_PREDICTIONS.csv',index=False)
 rows=[]
 for (split,model),a in paired.groupby(['split','model']):rows.append(dict(split=split,model=model,**metrics(a)))
 met=pd.DataFrame(rows);met.to_csv(out/'METRICS.csv',index=False)
 rows=[]
 for (split,model,s),a in paired.groupby(['split','model','section']):rows.append(dict(split=split,model=model,section=s,**metrics(a)))
 pd.DataFrame(rows).to_csv(out/'SECTION_METRICS.csv',index=False)
 side=[]
 for (split,model),a in paired.dropna(subset=['left_pred_mm','right_pred_mm']).groupby(['split','model']):
  for name in ['left','right']:
   e=a[name+'_pred_mm']-a[name+'_mm'];side.append(dict(split=split,model=model,side=name,n=len(a),MAE_mm=float(abs(e).mean()),RMSE_mm=float(np.sqrt((e*e).mean())),bias_mm=float(e.mean())))
 pd.DataFrame(side).to_csv(out/'WHEELPATH_METRICS.csv',index=False)
 plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white','axes.titleweight':'bold'})
 fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained');monthly=pd.read_csv(M/'MONTHLY_PROGRESSION.csv',parse_dates=['date'])
 colors={'FEM_primary':'#007e91','linear_ESAL':'#d17625','lab_power_ESAL':'#8a62a6','persistence':'#777777'}
 labels={'FEM_primary':'MnROAD FEM','linear_ESAL':'Linear ESAL','lab_power_ESAL':'Lab-power ESAL','persistence':'Persistence'}
 for ax,(s,a) in zip(axes.flat,paired.groupby('section')):
  t=a[a.model=='FEM_primary'];train=t[t.split=='calibration'];test=t[t.split=='evaluation']
  ax.axvspan(pd.Timestamp('1997-01-01'),pd.to_datetime(t.date).max()+pd.Timedelta(days=20),color='#e8eef4',zorder=0)
  for model in colors:
   b=a[a.model==model]
   if model=='FEM_primary':b=monthly[monthly.section==s].rename(columns={'y_mm':'y_pred_mm'})
   ax.plot(pd.to_datetime(b.date),b.y_pred_mm,color=colors[model],lw=2 if model=='FEM_primary' else 1.2,label=labels[model])
  ax.scatter(pd.to_datetime(train.date),train.y_mm,c='#262d35',s=25,zorder=5,label='Calibration measurements')
  ax.scatter(pd.to_datetime(test.date),test.y_mm,facecolor='white',edgecolor='#262d35',s=40,zorder=5,label='Later measurements')
  ax.set(title=f'Cell {s.split("-")[0]} · {metrics(test)["RMSE_mm"]:.2f} mm later RMSE',ylabel='Max of mean wheelpath depths (mm)',ylim=(0,None));ax.xaxis.set_major_locator(mdates.YearLocator());ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'));ax.grid(axis='y',alpha=.2)
 handles,labels_=axes.flat[0].get_legend_handles_labels();fig.legend(handles,labels_,loc='outside lower center',ncol=3,frameon=False);fig.suptitle('MnROAD rutting progression — fixed stations, earlier calibration / later evaluation',fontsize=15)
 fig.savefig(out/'PROGRESSION.png',dpi=180);plt.close(fig)
 surf=pd.read_csv(M/'SURFACES.csv');fig,axes=plt.subplots(2,2,figsize=(11,7),layout='constrained')
 for ax,(s,a) in zip(axes.flat,surf.groupby('section')):
  dates=sorted(a.date.unique());select=[dates[0],dates[min(7,len(dates)-1)],dates[-1]]
  for date,color in zip(select,['#a9bec6','#4c9dad','#007e91']):
   b=a[a.date==date];w=b.permanent_down_mm.to_numpy(copy=True);w-=np.interp(-1.8288,b.x_m,w);ax.plot(b.x_m,-w,label=date,color=color,lw=2)
  ax.set(title='Cell '+s.split('-')[0],xlabel='Transverse coordinate (m)',ylabel='Modeled elevation, fixed left datum (mm)');ax.grid(alpha=.2);ax.legend(frameon=False,fontsize=8)
 fig.suptitle('Conditional FEM surfaces — no measured transverse profiles used',fontsize=14);fig.savefig(out/'SURFACES.png',dpi=180);plt.close(fig)
 summary=dict(evaluation_rows=int((truth.split=='evaluation').sum()),calibration_rows=int((truth.split=='calibration').sum()),sections=int(truth.section.nunique()),station_panel_count=8,freeze_verified=True,metrics=met[met.split=='evaluation'].to_dict('records'))
 (out/'RESULT.json').write_text(json.dumps(summary,indent=2));print(met.to_string(index=False))

if __name__=='__main__':main()
