from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/pde_pinn_force_matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from pde_pinn_elastic.src.autodiff_mechanics import displacement_strain_stress
from pde_pinn_elastic.src.boundary_conditions import exact_cosine_load_n_per_m
from pde_pinn_elastic.src.collocation import generate_collocation
from pde_pinn_elastic.src.config import load_config
from pde_pinn_elastic.src.losses import compute_losses
from pde_pinn_elastic.src.materials import stack_from_config
from pde_pinn_elastic.src.network import build_network
from pde_pinn_elastic.src.nondimensional import Scales


ROOT=Path(__file__).resolve().parents[1]


def load_run(directory:Path):
    config=load_config(directory/"effective_config.yaml"); stack=stack_from_config(config); scales=Scales.from_config(config); model=build_network(config,len(stack.layers)).to(dtype=torch.float64); model.load_state_dict(torch.load(directory/"best_model.pt",map_location="cpu",weights_only=False)["model_state"]); model.eval(); return config,stack,scales,model


def force_at_resolution(config,stack,scales,model,n):
    width=float(config["geometry"]["width_m"]); depth=float(config["geometry"]["depth_m"]); x=np.linspace(-width/2,width/2,n); z=np.linspace(0,depth,n); dtype=torch.float64
    bottom=torch.tensor(np.column_stack([x,np.full_like(x,depth)])/scales.length_m,dtype=dtype,requires_grad=True); bf=displacement_strain_stress(model,bottom,stack.layers[-1],scales,layer_index=0); rb=torch.trapezoid(bf.szz[:,0],bottom[:,0])
    sides=[]
    for xside,sign in ((-width/2,-1.0),(width/2,1.0)):
        coordinates=torch.tensor(np.column_stack([np.full_like(z,xside),z])/scales.length_m,dtype=dtype,requires_grad=True); sf=displacement_strain_stress(model,coordinates,stack.layers[0],scales,layer_index=0); sides.append(sign*torch.trapezoid(sf.txz[:,0],coordinates[:,1]))
    surface=torch.tensor(np.column_stack([x,np.zeros_like(x)])/scales.length_m,dtype=dtype,requires_grad=True); top=displacement_strain_stress(model,surface,stack.layers[0],scales,layer_index=0); predicted=-torch.trapezoid(top.szz[:,0],surface[:,0]); applied=exact_cosine_load_n_per_m(config["loading"])/scales.force_scale_n_per_m; imbalance=rb+sum(sides)+applied
    return {"quadrature_points":n,"bottom_reaction_star":float(rb.detach()),"lateral_reaction_star":float(sum(sides).detach()),"predicted_surface_load_star":float(predicted.detach()),"prescribed_load_star":applied,"vertical_imbalance_fraction":float(torch.abs(imbalance).detach())/applied,"surface_traction_integral_error_fraction":abs(float(predicted.detach())-applied)/applied}


def gradient_diagnostics(config,stack,scales,model):
    points=generate_collocation(config,stack,scales,seed=int(config["experiment"]["seed"])+991,validation=True); weights={key:float(config["training"]["stages"][-1]["weights"].get(key,0)) for key in ("equilibrium","surface","bottom","sides","interface_u","interface_t","force")}; result=compute_losses(model,points,config,stack,scales,weights,dtype=torch.float64,device=torch.device("cpu")); params=[p for p in model.parameters() if p.requires_grad]; rows=[]
    for key,value in result.components.items():
        weighted=float(weights.get(key,0))*value
        if not weighted.requires_grad: norm=0.0
        else:
            grads=torch.autograd.grad(weighted,params,retain_graph=True,allow_unused=True); norm=float(torch.sqrt(sum(torch.sum(g.square()) for g in grads if g is not None)).detach())
        rows.append({"loss_group":key,"normalized_loss":float(value.detach()),"weight":weights.get(key,0),"weighted_contribution":float(weighted.detach()),"parameter_gradient_norm":norm})
    return rows


def main():
    output=ROOT; rows=[]; gradient_rows=[]
    for seed in (3103,3104,3105):
        directory=ROOT.parent/"results"/"homogeneous_block"/f"seed_{seed}"; config,stack,scales,model=load_run(directory)
        for n in (17,33,65,129,257,513,1025,2049,4097): rows.append({"run":f"baseline_seed_{seed}",**force_at_resolution(config,stack,scales,model,n)})
        if seed==3103:
            for row in gradient_diagnostics(config,stack,scales,model): gradient_rows.append({"run":"baseline_seed_3103",**row})
    frame=pd.DataFrame(rows); frame.to_csv(output/"force_quadrature_diagnostic.csv",index=False); pd.DataFrame(gradient_rows).to_csv(output/"homogeneous_gradient_diagnostic.csv",index=False)
    figure,axis=plt.subplots(figsize=(7,4),constrained_layout=True)
    for run,group in frame.groupby("run"): axis.semilogx(group["quadrature_points"],100*group["vertical_imbalance_fraction"],"o-",label=run)
    axis.set_xlabel("quadrature points per boundary"); axis.set_ylabel("vertical force imbalance (%)"); axis.set_title("Homogeneous force quadrature convergence"); axis.legend(fontsize=8); figure.savefig(output/"figures"/"homogeneous_force_quadrature.png",dpi=180); plt.close(figure)
    print(frame.groupby("run").tail(1).to_string(index=False))


if __name__=="__main__": main()
