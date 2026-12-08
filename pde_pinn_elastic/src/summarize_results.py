from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/pde_pinn_matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from .config import load_config
from .interface_conditions import interface_residuals
from .materials import stack_from_config
from .network import build_network
from .nondimensional import Scales


ROOT = Path(__file__).resolve().parents[1]


def _read(path): return json.loads(path.read_text(encoding="utf-8"))


def main():
    summary = ROOT / "results" / "summary"; summary.mkdir(parents=True, exist_ok=True)
    rows=[]
    for seed in (3103,3104,3105):
        directory=ROOT/"results"/"homogeneous_block"/f"seed_{seed}"; metrics=_read(directory/"metrics.json"); run=_read(directory/"run_manifest.json")
        rows.append({"seed":seed,"equilibrium_rmse_star":metrics["pde"]["equilibrium_rmse_star"],"equilibrium_p99_star":metrics["pde"]["equilibrium_percentiles_star"]["99"],"equilibrium_max_star":metrics["pde"]["equilibrium_max_star"],"force_imbalance_fraction":metrics["pde"]["validation_losses"]["force_imbalance_fraction"],"surface_deflection_nrmse":metrics["surface"]["metrics"]["nrmse"],"uz_nrmse":metrics["benchmark_fields"]["uz_m"]["nrmse"],"szz_nrmse":metrics["benchmark_fields"]["szz_pa"]["nrmse"],"ux_nrmse":metrics["benchmark_fields"]["ux_m"]["nrmse"],"sxx_nrmse":metrics["benchmark_fields"]["sxx_pa"]["nrmse"],"uz_lin_ccc":metrics["benchmark_fields"]["uz_m"]["lin_ccc"],"training_seconds":run["wall_seconds"],"peak_rss_delta_mb":run["peak_rss_delta_mb"]})
    seed_frame=pd.DataFrame(rows); seed_frame.to_csv(summary/"homogeneous_seed_summary.csv",index=False)
    sensitivity=[]
    for label,directory in [("baseline_48x_full",ROOT/"results"/"homogeneous_block"/"seed_3103"),("half_collocation",ROOT/"results"/"homogeneous_block"/"sensitivity_half_density"),("width_32",ROOT/"results"/"homogeneous_block"/"sensitivity_width32")]:
        metrics=_read(directory/"metrics.json"); run=_read(directory/"run_manifest.json")
        sensitivity.append({"case":label,"parameters":run["resource_estimate"]["parameter_count"],"train_points":run["resource_estimate"]["train_points_per_resample"],"equilibrium_rmse_star":metrics["pde"]["equilibrium_rmse_star"],"force_imbalance_fraction":metrics["pde"]["validation_losses"]["force_imbalance_fraction"],"uz_nrmse":metrics["benchmark_fields"]["uz_m"]["nrmse"],"szz_nrmse":metrics["benchmark_fields"]["szz_pa"]["nrmse"],"training_seconds":run["wall_seconds"]})
    pd.DataFrame(sensitivity).to_csv(summary/"homogeneous_sensitivity_summary.csv",index=False)

    # Evaluate the failed refined interface solution at predeclared epsilons.
    directory=ROOT/"results"/"two_layer"/"refined_seed_3103"
    effective = directory/"effective_config.yaml"
    config=load_config(effective if effective.exists() else ROOT/"configs"/"two_layer_smoke.yaml")
    stack=stack_from_config(config); scales=Scales.from_config(config)
    model=build_network(config,len(stack.layers)).to(dtype=torch.float64); model.load_state_dict(torch.load(directory/"best_model.pt",map_location="cpu",weights_only=False)["model_state"]); model.eval(); x=np.linspace(-2,2,401); zi=stack.interfaces_m[0]; interface_rows=[]
    for epsilon in (0.00025,0.0005,0.001):
        minus=torch.tensor(np.column_stack([x,np.full_like(x,zi-epsilon)])/scales.length_m,dtype=torch.float64,requires_grad=True); plus=torch.tensor(np.column_stack([x,np.full_like(x,zi+epsilon)])/scales.length_m,dtype=torch.float64,requires_grad=True)
        jumps=interface_residuals(model,minus,plus,0,stack,scales); interface_rows.append({"epsilon_m":epsilon,**{key+"_rmse_star":float(torch.sqrt(torch.mean(value.square())).detach()) for key,value in jumps.items()}})
    pd.DataFrame(interface_rows).to_csv(summary/"interface_epsilon_sensitivity.csv",index=False)

    figure,axes=plt.subplots(1,2,figsize=(9,3.8),constrained_layout=True)
    axes[0].bar(seed_frame["seed"].astype(str),seed_frame["equilibrium_rmse_star"],label="equilibrium RMSE"); axes[0].plot(seed_frame["seed"].astype(str),seed_frame["force_imbalance_fraction"],"o-",color="tab:red",label="force imbalance"); axes[0].set_ylabel("dimensionless / fraction"); axes[0].set_title("Homogeneous seed stability"); axes[0].legend(fontsize=8)
    axes[1].bar(seed_frame["seed"].astype(str),seed_frame["uz_nrmse"],label="uz NRMSE"); axes[1].plot(seed_frame["seed"].astype(str),seed_frame["szz_nrmse"],"o-",color="tab:orange",label="szz NRMSE"); axes[1].set_title("Independent FEM agreement"); axes[1].legend(fontsize=8)
    figure.savefig(summary/"homogeneous_seed_stability.png",dpi=180); plt.close(figure)
    manufactured=pd.read_csv(ROOT/"results"/"manufactured_solution"/"convergence.csv"); figure,axis=plt.subplots(figsize=(7,4),constrained_layout=True)
    for column in ("validation_eq_rmse_star","validation_u_rmse_star","validation_bc_rmse_star"): axis.plot(manufactured["epoch"],manufactured[column],label=column)
    axis.set_yscale("log"); axis.set_xlabel("epoch"); axis.set_ylabel("dimensionless RMSE"); axis.set_title("Manufactured-solution convergence"); axis.legend(fontsize=8); figure.savefig(ROOT/"results"/"manufactured_solution"/"convergence.png",dpi=180); plt.close(figure)
    print(seed_frame.to_string(index=False))


if __name__ == "__main__": main()
