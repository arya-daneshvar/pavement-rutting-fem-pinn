"""Paired later-survey scoring of the frozen, strain-screened forecast."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
P=Path(__file__).resolve().parent;M=P/'model_002';E=P/'evaluation_002'

def main():
 freeze=json.loads((M/'FREEZE.json').read_text())
 for name,digest in freeze['files'].items():
  if hashlib.sha256((P/name).read_bytes()).hexdigest()!=digest:raise ValueError('freeze changed: '+name)
 E.mkdir(exist_ok=True);truth=pd.read_csv(P/'inputs/evaluation_depths_RESERVED.csv');pred=pd.read_csv(M/'PREDICTIONS_FROZEN.csv');a=pred.merge(truth[['section','date','y_mm','left_mm','right_mm']],on=['section','date'],validate='many_to_one');a['error_mm']=a.y_pred_mm-a.y_mm;a.to_csv(E/'PAIRED_PREDICTIONS.csv',index=False)
 def metric(b):
  err=b.y_pred_mm-b.y_mm;return dict(n=len(b),MAE_mm=float(abs(err).mean()),RMSE_mm=float(np.sqrt((err**2).mean())),bias_mm=float(err.mean()),max_abs_error_mm=float(abs(err).max()))
 rows=[dict(model=model,**metric(b)) for model,b in a.groupby('model')];metrics=pd.DataFrame(rows);metrics.to_csv(E/'METRICS.csv',index=False)
 pd.DataFrame([dict(section=s,model=model,**metric(b)) for (s,model),b in a.groupby(['section','model'])]).to_csv(E/'SECTION_METRICS.csv',index=False)
 monthly=pd.read_csv(M/'MONTHLY_PROGRESSION.csv',parse_dates=['date']);cal=pd.read_csv(P/'inputs/calibration_surveys.csv',parse_dates=['date']);params=pd.read_csv(M/'PARAMETERS.csv').set_index('section')
 plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
 fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained');styles={'FEM_bounded_last_anchor':('#007e91','Bounded FEM'),'linear_ESAL_last_anchor':('#d17625','Linear ESAL'),'lab_power_ESAL_last_anchor':('#8a62a6','Lab-power ESAL'),'persistence':('#777777','Persistence')}
 for ax,(s,b) in zip(axes.flat,a.groupby('section')):
  training=cal[cal.section==s];last=training.sort_values('date').iloc[-1];test=b[b.model=='FEM_bounded_last_anchor'];ax.axvspan(last.date,pd.to_datetime(test.date).max()+pd.Timedelta(days=20),color='#edf1f5',zorder=0)
  for model,(color,label) in styles.items():
   line=b[b.model==model].sort_values('date')
   if model=='FEM_bounded_last_anchor':line=monthly[monthly.section==s].rename(columns={'y_mm':'y_pred_mm'})
   else:line=pd.concat([pd.DataFrame([dict(date=last.date,y_pred_mm=last.y_mm)]),line[['date','y_pred_mm']]])
   ax.plot(pd.to_datetime(line.date),line.y_pred_mm,lw=2 if model.startswith('FEM') else 1.2,color=color,label=label)
  ax.scatter(training.date,training.y_mm,color='#282d35',s=24,zorder=5,label='Earlier measurements');ax.scatter(pd.to_datetime(test.date),test.y_mm,facecolor='white',edgecolor='#282d35',s=40,zorder=5,label='Later measurements')
  ax.set(title=f'Cell {s.split("-")[0]} · later RMSE {metric(test)["RMSE_mm"]:.2f} mm',ylabel='Max of mean wheelpath rut depths (mm)',ylim=(0,None));ax.xaxis.set_major_locator(mdates.YearLocator());ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'));ax.grid(axis='y',alpha=.2)
 handles,labels=axes.flat[0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside lower center',ncol=3,frameon=False);fig.suptitle('MnROAD: strain-screened FEM forecasts from the last earlier survey',fontsize=15);fig.savefig(E/'PROGRESSION.png',dpi=180);plt.close(fig)
 result=dict(conditional_temporal_evaluation_rows=18,sections=4,all_models_origin='last calibration survey',strain_screen='maximum saved integration-point permanent zz strain <= .05 over declared forcing horizon',full_field_mechanics_qualified=False,metrics=rows)
 (E/'RESULT.json').write_text(json.dumps(result,indent=2));print(metrics.to_string(index=False))

if __name__=='__main__':main()
