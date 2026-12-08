"""Export station-level comparisons and diagnostics with consistent plot scales."""
import os
os.environ.setdefault("MPLBACKEND","Agg")
from pathlib import Path
from argparse import ArgumentParser
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from data import ANCHOR, HERE, STATIONS

INK="#14263a"
BLUE="#116c86"
ORANGE="#bd5932"
GREEN="#427859"
MUTED="#68788a"
GRAY="#8693a0"
mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"text.color":INK,
    "axes.labelcolor":INK,"axes.titlecolor":INK,"axes.edgecolor":"#c4cdd4",
    "xtick.color":MUTED,"ytick.color":MUTED,"axes.spines.top":False,"axes.spines.right":False,
    "axes.grid":True,"grid.color":"#e1e8ee","grid.linewidth":.65,"axes.axisbelow":True})
NAMES=["Persistence","FEM linear","FEM hardening","FEM neural","Field-only neural"]
COLORS=[GRAY,"#72548c",BLUE,ORANGE,GREEN]

def meta(fig,title,subtitle):
    fig.text(.07,.97,title,fontsize=20,fontweight="bold",va="top")
    fig.text(.07,.902 if fig.get_figheight()<5 else .927,subtitle,fontsize=10,color=MUTED,va="top")

def profiles(p):
    a = pd.read_csv(p/"paired_profiles.csv",parse_dates=["day","anchor_day"])
    r = pd.read_csv(p/"rut_predictions.csv",parse_dates=["day"])
    last=a.loc[(a.run=="main")&(a.day==a.day.max())]
    fig, axs = plt.subplots(2,4,figsize=(15,7.2),sharey=True,sharex=True)
    meta(fig,"One survey, eight independent transverse cuts",
         "MnROAD Cell 235 · 7 May 2020 · loaded inside lane · each curve uses its own October 2018 anchor")
    for ax,s in zip(axs.flat,STATIONS):
        z=last[last.station==s]
        q=z[z.model=="FEM hardening"]
        ax.plot(q.x_m,q.actual_mm,color=INK,lw=2,label="Measured ALPS")
        ax.plot(q.x_m,q.anchor_mm,color=GRAY,lw=1.25,ls=":",label="Persistence")
        ax.plot(q.x_m,q.predicted_mm,color=BLUE,lw=1.4,ls="--",label="Hardening FEM")
        q=z[z.model=="FEM neural"]
        ax.plot(q.x_m,q.predicted_mm,color=ORANGE,lw=1.3,ls="-.",label="FEM + neural law")
        ax.axhline(0,color="#98a9b5",lw=.55)
        ax.set_title(f"Sta. {s//100}+{s%100:02d}",loc="left",fontweight="bold")
        ax.set_xticks([.5,1.5,2.5,3.5])
    for ax in axs[-1,:]: ax.set_xlabel("Offset from centreline (m)")
    for ax in axs[:,0]: ax.set_ylabel("Registered elevation (mm)")
    handles,labels=axs[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",bbox_to_anchor=(.5,.095),ncol=4,frameon=False)
    fig.text(.07,.055,"The curves share a fixed transverse datum. Absolute elevation and crossfall are removed.",fontsize=9,color=MUTED)
    fig.subplots_adjust(top=.855,bottom=.195,left=.07,right=.975,wspace=.19,hspace=.31)
    fig.savefig(p/"May_2020_station_profiles.png",dpi=190)
    plt.close(fig)

    source=pd.read_csv(p/"full_timeline_profiles.csv",parse_dates=["day","origin_day"])
    fig,axs=plt.subplots(2,4,figsize=(15,7.4),sharey=True,sharex=True)
    meta(fig,"How the transverse profile developed",
         "MnROAD Cell 235 · one curve per observed date and station · shape change from the first usable survey")
    dates=sorted(source.day.unique())
    hues=["#68788a","#6f88a1",BLUE,"#508059","#9b7648",ORANGE]
    for ax,s in zip(axs.flat,STATIONS):
        q=source[(source.station==s)&(source.model=="FEM hardening")]
        g=q[q.day==q.day.min()].actual_mm.to_numpy()
        for day,hue in zip(dates,hues):
            h=q[q.day==day]
            if h.empty:
                continue
            ax.plot(h.x_m,h.actual_mm.to_numpy()-g,color=hue,lw=1.35)
            if day in (dates[2],dates[-1]):
                ax.plot(h.x_m,h.predicted_mm.to_numpy()-g,color=hue,lw=1.25,ls="--")
        ax.axhline(0,color="#98a9b5",lw=.55)
        ax.set_title(f"Sta. {s//100}+{s%100:02d}",loc="left",fontweight="bold")
        ax.set_xticks([.5,1.5,2.5,3.5])
    for ax in axs[-1,:]:ax.set_xlabel("Offset from centreline (m)")
    for ax in axs[:,0]:ax.set_ylabel("Elevation change (mm)")
    handles=[Line2D([],[],color=c,label=pd.Timestamp(d).strftime("%b %Y")) for d,c in zip(dates,hues)]
    handles.append(Line2D([],[],color=INK,ls="--",label="Hardening FEM"))
    fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.5,.088),ncol=7,frameon=False)
    fig.text(.07,.05,"The FEM curves use each station’s first survey as the sole profile anchor. Two stations first appear in June 2018.",fontsize=9,color=MUTED)
    fig.subplots_adjust(top=.855,bottom=.223,left=.07,right=.975,wspace=.21,hspace=.31)
    fig.savefig(p/"Profile_evolution.png",dpi=190)
    plt.close(fig)

    fig,axs=plt.subplots(2,4,figsize=(15,7.5),sharey=True,sharex=True)
    meta(fig,"Wheelpath rut depth over time, station by station",
         "MnROAD Cell 235 · loaded inside lane · depths derived from the same registered trace operator")
    ru=pd.read_csv(p/"alps_scan_audit.csv",parse_dates=["day"])
    ru=ru[(ru.lane=="Inside")&(ru.scan==1)]
    for ax,s in zip(axs.flat,STATIONS):
        z=ru[ru.station==s].sort_values("day")
        for side,col in [("inner",BLUE),("outer",ORANGE)]:
            ax.plot(z.day,z["trace_"+side],color=col,marker="o",ms=3,lw=1.1)
            for mod,style in [("FEM hardening","--"),("FEM neural",":")]:
                h=r[(r.run=="main")&(r.station==s)&(r.model==mod)&(r.wheelpath==side)].sort_values("day")
                y0=z.loc[z.day==ANCHOR,"trace_"+side].iloc[0]
                ax.plot([ANCHOR,*h.day],[y0,*h.trace_rut_pred_mm],ls=style,color=col,lw=1.3)
        ax.axvline(ANCHOR,lw=.8,ls=":",color=GRAY)
        ax.set_title(f"Sta. {s//100}+{s%100:02d}",loc="left",fontweight="bold")
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    for ax in axs[:,0]:ax.set_ylabel("Rut depth (mm)")
    handles=[Line2D([],[],color=BLUE,label="Inner wheelpath"),Line2D([],[],color=ORANGE,label="Outer wheelpath"),
             Line2D([],[],color=INK,marker="o",label="Measured ALPS"),
             Line2D([],[],color=INK,ls="--",label="Hardening FEM"),
             Line2D([],[],color=INK,ls=":",label="FEM + neural law")]
    fig.legend(handles=handles,ncol=5,loc="lower center",bbox_to_anchor=(.5,.088),frameon=False)
    fig.text(.07,.05,"The vertical marker is the October 2018 calibration cutoff. Each later date uses its actual logged traffic and temperatures.",fontsize=9,color=MUTED)
    fig.subplots_adjust(top=.855,bottom=.175,left=.07,right=.975,wspace=.21,hspace=.31)
    fig.savefig(p/"Wheelpath_rut_timeline.png",dpi=190)
    plt.close(fig)

def checks(p):
    df=pd.read_csv(p/"paired_profiles.csv")
    main=df[df.run=="main"].copy()
    by=main.groupby(["day","station","model"]).error_mm.apply(lambda x:np.sqrt(np.mean(x*x))).unstack()
    a=by.sub(by.Persistence,axis=0)
    metrics=pd.read_csv(p/"metrics.csv")
    table=metrics[metrics.run=="main"].pivot(index="model",columns="target",values="rmse").loc[NAMES]
    fig,axs=plt.subplots(1,3,figsize=(13.5,4.8))
    meta(fig,"Forecast skill against the October 2018 baseline",
         "Three held-out surveys, eight stations per date · shorter bars and negative changes are better")
    ax=axs[0]
    for i,(label,c) in enumerate(zip(NAMES,COLORS)):
        ax.barh(i,table.loc[label,"Transverse profile"],.62,color=c)
    ax.invert_yaxis()
    ax.set_yticks(range(5),NAMES)
    ax.set_xlabel("Profile elevation RMSE (mm)")
    ax.set_title("A. Profile shape",loc="left",fontweight="bold")
    ax=axs[1]
    for i,(label,c) in enumerate(zip(NAMES,COLORS)):
        ax.barh(i,table.loc[label,"ALPS data rut"],.62,color=c)
        ax.text(table.loc[label,"ALPS data rut"]+.035,i,f'{table.loc[label,"ALPS data rut"]:.2f}',va="center",fontsize=9)
    ax.invert_yaxis()
    ax.set_yticks([])
    ax.set_xlim(0,max(table["ALPS data rut"])*1.24)
    ax.set_xlabel("Trace-derived rut RMSE (mm)")
    ax.set_title("B. Rut depths",loc="left",fontweight="bold")
    ax=axs[2]
    for y,n in enumerate(["FEM linear","FEM hardening","FEM neural"]):
        i=NAMES.index(n)
        # Offsets make superposed station errors readable without random jitter.
        o=np.tile(np.linspace(-.19,.19,8),3)
        ax.scatter(a[n],y+o,s=15,color=COLORS[i],alpha=.65)
    ax.axvline(0,color=INK,lw=.9)
    ax.set_yticks(range(3),["Linear","Hardening","Neural"])
    ax.invert_yaxis()
    ax.set_xlabel("Change in station profile RMSE (mm)")
    ax.set_title("C. Individual station-surveys",loc="left",fontweight="bold")
    fig.subplots_adjust(top=.81,bottom=.17,left=.135,right=.978,wspace=.52)
    fig.savefig(p/"Holdout_comparison.png",dpi=195)
    plt.close(fig)

if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,default=HERE/"results")
    out=cli.parse_args().out
    profiles(out)
    checks(out)
