"""Plot the paired per-section rut differences for both cohorts."""
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
fig, axes = plt.subplots(1,2,figsize=(10,4.0),sharex=True,layout='constrained')
for ax,path,title in zip(axes,(HERE,HERE/'confirmation'),('First cohort','Confirmation cohort')):
    d = pd.read_csv(path/'section_scores.csv').pivot(index='section',columns='model',values='section_rut_mse').pow(.5)
    y = range(len(d))
    ax.scatter(d['shared power']-d.persistence,y,color='#147288',s=35,label='Local gain',zorder=3)
    ax.scatter(d['cross-section gain']-d.persistence,y,color='#a35b36',s=35,marker='D',label='Transferred gain',zorder=3)
    ax.axvline(0,color='#434951',linewidth=1)
    ax.grid(axis='y',alpha=.16)
    ax.set(yticks=list(y),yticklabels=[i.split('_CN')[0].replace('_','-') for i in d.index],title=title)
    ax.spines[['right','top']].set_visible(False)
    ax.legend(loc='lower right',frameon=False,fontsize=8)
fig.supxlabel('Section rut-depth RMSE difference from persistence (mm)')
fig.savefig(HERE/'paired_rut_error.png',dpi=180)
