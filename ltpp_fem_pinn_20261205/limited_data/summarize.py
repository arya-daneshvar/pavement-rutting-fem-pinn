"""Summarize matched subset comparisons and draw held-section learning curves."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
MODELS = {
    "PINN": "#007b70",
    "Data-only MLP": "#a24415",
    "FEM-feature MLP": "#7350a1",
    "Boosted trees": "#2154a0",
    "Calibrated FEM": "#97741d",
    "Persistence": "#404040",
}


def main():
    runs = pd.read_csv(HERE / "runs.csv")
    paired = runs.pivot(index=["mode", "fraction", "subset_seed"], columns="model", values="rmse_mm")
    other = paired.columns.drop("PINN")
    delta = paired[other].rsub(paired["PINN"], axis=0)
    comparisons = delta.stack().dropna().rename("delta_mm").reset_index()
    comparisons["pinn_win"] = comparisons.delta_mm.lt(0)
    comparisons.groupby(["mode", "fraction", "model"]).agg(
        mean_delta_mm=("delta_mm", "mean"), pinn_wins=("pinn_win", "sum"),
        repeats=("pinn_win", "size")).to_csv(HERE / "paired_comparisons.csv")

    summary = pd.read_csv(HERE / "summary.csv")
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    for ax, (mode, title) in zip(axes, (("anchored", "With a prior rut survey"),
                                          ("cold_start", "Without a prior rut survey"))):
        for method, color in MODELS.items():
            curve = summary.loc[summary["mode"].eq(mode) & summary.model.eq(method)].sort_values("fraction")
            if curve.empty:
                continue
            ax.plot(100*curve.fraction, curve["mean"], "o-", lw=2 if method == "PINN" else 1.3,
                    markersize=4, color=color, label=method)
            if method == "PINN":
                ax.fill_between(100*curve.fraction, curve["min"], curve["max"], color=color, alpha=.13)
        ax.set(title=title, xlabel="Physical training sections retained (%)",
               ylabel="Held-section RMSE (mm)", xticks=[10, 25, 50, 75, 100])
        ax.grid(axis="y", alpha=.22)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False)
    figure.savefig(HERE / "LTPP_Rutting_Learning_Curves.png", dpi=170)


if __name__ == "__main__":
    main()
