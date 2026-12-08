"""Plot the locked LTPP visit benchmark."""
from pathlib import Path

import json

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
data = pd.read_csv(HERE/'visits.csv',parse_dates=['date'])
models = {
    'Gain + exposure-tuned PINN': ('Fine-tuned PINN / persistence', '#176e88', '-'),
    'Slow hardening sensitivity': ('Slower hardening sensitivity', '#ab5279', '--'),
    'Field-only linear drift': ('Field-only linear trend', '#be7025', ':'),
}
fig, ax = plt.subplots(figsize=(8,4.2),layout='constrained')
anchor = pd.Timestamp(json.loads((HERE/'calibration.json').read_text())['origin'])
station = pd.read_csv(HERE/'predictions.csv',parse_dates=['date'])
full = station[station.model == 'Persistence'].groupby('date').size().idxmax()
anchor_depth = station[(station.model == 'Persistence') & (station.date == full)].groupby('side').anchor_mm.mean().max()
for key,(label,color,style) in models.items():
    d = data[data.model == key]
    dates = [anchor,*d.date]
    depths = [anchor_depth,*d.predicted_mm]
    ax.plot(dates,depths,style,color=color,lw=2,label=label)
d = data[data.model == 'Persistence']
ax.scatter(d.date.iloc[1:],d.observed_mm.iloc[1:],color='#232833',zorder=4,label='Observed, full visits')
ax.scatter(d.date.iloc[:1],d.observed_mm.iloc[:1],facecolor='white',edgecolor='#232833',
           zorder=4,label='Observed, partial visit')
ax.scatter([anchor],[anchor_depth],marker='D',color='#232833',zorder=4,label='Measured anchor')
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
ax.set(title='LTPP 27-6251 · forecast from March 1995',ylabel='Maximum mean wire rut depth (mm)')
ax.grid(axis='y',alpha=.22)
ax.spines[['top','right']].set_visible(False)
ax.legend(frameon=False,fontsize=8,ncol=2)
fig.savefig(HERE/'rut_forecast.png',dpi=180)
