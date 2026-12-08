from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
p=Path(__file__).resolve().parent
d=pd.read_csv(p/'PROFILE_PREDICTIONS.csv')
d=d[d.date.eq(d.date.max())]
fig,axes=plt.subplots(2,3,figsize=(13,7),sharex=True,sharey=True,layout='constrained')
stations=d.station_m.unique()
for ax,s in zip(axes.flat,stations[[0,2,4,6,8,10]]):
 g=d[d.station_m.eq(s)]
 for c,label,style,color in [('origin','1994 starting profile',':','#7e8796'),('uniform','Uniform FEM','--','#d78638'),('spatial','FWD-informed FEM','-','#177b8b'),('observed','2003 measurement','o-','#242c37')]:
  ax.plot(g.x_m,g[c+'_mm'],style,color=color,label=label,markersize=3)
 ax.set_title(f'Station {s:.1f} m')
 ax.grid(alpha=.23)
 ax.label_outer()
fig.suptitle('Vermont GPS-1 · 50-1002 CN1 · 26 November 2003',fontweight='bold')
fig.supxlabel('Transverse offset (m)')
fig.supylabel('Elevation relative to edge chord (mm)')
axes.flat[0].legend(fontsize=7,loc='lower left')
fig.savefig(p/'LTPP_50-1002_profiles.png',dpi=160)
