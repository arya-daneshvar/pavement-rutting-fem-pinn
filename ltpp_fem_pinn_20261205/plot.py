"""Plot held-section RMSE from the saved evaluation."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

here=Path(__file__).resolve().parent
modes=("anchored","cold_start")
labels=["Persistence","Fixed-law FEM","Calibrated FEM","PINN","FEM-feature MLP","Data-only MLP","Boosted trees"]
fig, axes=plt.subplots(1,2,figsize=(10.5,4.4),sharey=True)
for axis,mode,title in zip(axes,modes,("With a prior rut survey","Without a prior rut survey")):
    data=pd.read_csv(here/"results"/mode/"metrics.csv").query("role=='section_holdout'").set_index("model")
    for i,label in enumerate(labels):
        if label in data.index:
            value=data.at[label,"rmse_mm"]
            axis.barh(i,value,color="#1c6692" if label=="PINN" else "#adc0cc",height=.59)
            axis.text(value+.12,i,f"{value:.2f}",va="center",fontsize=9)
        else:
            axis.text(.1,i,"Requires prior survey",fontsize=8,va="center",color="#556571")
    axis.set(yticks=range(len(labels)),yticklabels=labels,xlim=(0,10.15),
             xlabel="Section-balanced RMSE (mm)",title=title)
    axis.grid(axis="x",alpha=.22)
    axis.set_axisbelow(True)
    axis.spines[["top","right","left"]].set_visible(False)
    axis.tick_params(axis="y",length=0)
axes[0].invert_yaxis()
fig.suptitle("LTPP wire-reference rut depth · 66 surveys on 18 held-out sections",fontweight="bold")
fig.tight_layout()
fig.savefig(here/"results"/"ltpp_holdout_comparison.png",dpi=180)
