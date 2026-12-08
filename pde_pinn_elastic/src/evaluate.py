from __future__ import annotations

import argparse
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

from .autodiff_mechanics import dimensional_fields, displacement_strain_stress, equilibrium_residual
from .boundary_conditions import cosine_pressure_numpy, exact_cosine_load_n_per_m, numerical_applied_load_n_per_m
from .collocation import generate_collocation
from .config import load_config
from .fem_benchmark import evaluate_points as evaluate_fem_points
from .fem_benchmark import save_solution, solve
from .interface_conditions import interface_residuals
from .losses import compute_losses
from .materials import stack_from_config
from .network import build_network
from .nondimensional import Scales


FIELD_NAMES = ("ux_m", "uz_m", "exx", "ezz", "gamma_xz", "sxx_pa", "szz_pa", "txz_pa")


def _load_model(config: dict, checkpoint: Path, stack, dtype, device):
    model = build_network(config, len(stack.layers)).to(device=device, dtype=dtype)
    saved = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(saved["model_state"])
    model.eval()
    return model


def evaluate_pinn_points(model, points_m, stack, scales, dtype, device, *, residual=False):
    points = np.asarray(points_m, dtype=float)
    layers = stack.layer_index(points[:, 1])
    displacement = np.zeros((len(points), 2)); strain = np.zeros((len(points), 3)); stress = np.zeros((len(points), 3))
    equilibrium = np.full((len(points), 2), np.nan)
    for layer_index, layer in enumerate(stack.layers):
        selected = np.flatnonzero(layers == layer_index)
        if not len(selected):
            continue
        coordinates = torch.tensor(points[selected] / scales.length_m, dtype=dtype, device=device, requires_grad=True)
        fields = displacement_strain_stress(model, coordinates, layer, scales, layer_index=layer_index)
        dimensional = dimensional_fields(fields, scales)
        displacement[selected] = dimensional["displacement_m"].detach().cpu().numpy()
        strain[selected] = dimensional["strain"].detach().cpu().numpy()
        stress[selected] = dimensional["stress_pa"].detach().cpu().numpy()
        if residual:
            equilibrium[selected] = equilibrium_residual(fields).detach().cpu().numpy()
    return {"displacement_m": displacement, "strain": strain, "stress_pa": stress, "equilibrium_star": equilibrium}


def _metrics(predicted, reference, scale):
    error = predicted - reference
    mae = float(np.mean(np.abs(error)))
    rmse = float(np.sqrt(np.mean(error**2)))
    if np.std(predicted) > 0 and np.std(reference) > 0:
        correlation = float(np.corrcoef(predicted, reference)[0, 1])
    else:
        correlation = float("nan")
    mean_p, mean_r = np.mean(predicted), np.mean(reference)
    var_p, var_r = np.var(predicted), np.var(reference)
    covariance = np.mean((predicted - mean_p) * (reference - mean_r))
    ccc = float(2 * covariance / max(var_p + var_r + (mean_p - mean_r) ** 2, 1e-30))
    return {"mae": mae, "rmse": rmse, "nrmse": rmse / max(float(scale), 1e-30), "correlation": correlation, "lin_ccc": ccc}


def _grid(config, stack):
    evaluation = config["evaluation"]
    width, depth = float(config["geometry"]["width_m"]), float(config["geometry"]["depth_m"])
    x = np.linspace(-width / 2, width / 2, int(evaluation["grid_nx"]))
    z = np.linspace(0, depth, int(evaluation["grid_nz"]))
    epsilon = float(config["interfaces"]["epsilon_m"])
    for interface in stack.interfaces_m:
        close = np.isclose(z, interface, atol=epsilon * 0.1)
        z[close] += epsilon
    xx, zz = np.meshgrid(x, z)
    return x, z, np.column_stack([xx.ravel(), zz.ravel()])


def _contour(path, x, z, values, title, label, interfaces, *, cmap="coolwarm"):
    figure, axis = plt.subplots(figsize=(7.2, 4.2), constrained_layout=True)
    image = axis.contourf(x, z, values, levels=40, cmap=cmap)
    for interface in interfaces:
        axis.axhline(interface, color="black", linewidth=0.8, linestyle="--")
    axis.invert_yaxis(); axis.set_xlabel("x (m)"); axis.set_ylabel("z (m, positive downward)"); axis.set_title(title)
    figure.colorbar(image, ax=axis, label=label)
    figure.savefig(path, dpi=180); plt.close(figure)


def _plot_geometry(path, config, stack):
    width = float(config["geometry"]["width_m"]); depth = float(config["geometry"]["depth_m"])
    figure, axis = plt.subplots(figsize=(8, 4.2), constrained_layout=True)
    colors = plt.cm.Set2(np.linspace(0, 1, len(stack.layers)))
    for color, layer in zip(colors, stack.layers):
        axis.fill_between([-width/2, width/2], layer.top_m, layer.bottom_m, color=color, alpha=.75, label=f"{layer.name}: E={layer.E_pa/1e6:g} MPa, ν={layer.nu:g}")
    half = float(config["loading"]["contact_half_width_m"]); center = float(config["loading"].get("center_m", 0.0))
    axis.annotate("smooth downward traction", xy=(center, 0), xytext=(center, -0.22*depth), ha="center", arrowprops={"arrowstyle":"->"})
    axis.plot([center-half, center+half], [0, 0], color="red", linewidth=4)
    axis.text(0, depth*1.05, "fixed: ux=uz=0", ha="center"); axis.text(-width/2, depth/2, "ux=0\nτxz=0", ha="right"); axis.text(width/2, depth/2, "ux=0\nτxz=0", ha="left")
    axis.set_xlim(-width*.65, width*.65); axis.set_ylim(depth*1.15, -depth*.3); axis.set_xlabel("x (m)"); axis.set_ylabel("z (m, positive downward)"); axis.legend(loc="lower center", ncol=len(stack.layers), fontsize=8)
    figure.savefig(path, dpi=180); plt.close(figure)


def _plot_collocation(path, collocation, stack, scales):
    figure, axis = plt.subplots(figsize=(7.2, 4.2), constrained_layout=True)
    for i, values in enumerate(collocation.interior):
        physical = values * scales.length_m; axis.scatter(physical[:,0], physical[:,1], s=4, alpha=.45, label=f"interior {stack.layers[i].name}")
    for label, values, marker in [("loaded",collocation.loaded_surface,"v"),("unloaded",collocation.unloaded_surface,"."),("bottom",collocation.bottom,"s")]:
        physical=values*scales.length_m; axis.scatter(physical[:,0],physical[:,1],s=10,marker=marker,label=label)
    for minus, plus in zip(collocation.interfaces_minus,collocation.interfaces_plus):
        physical=np.vstack([minus,plus])*scales.length_m; axis.scatter(physical[:,0],physical[:,1],s=3,color="black")
    axis.invert_yaxis(); axis.set_xlabel("x (m)"); axis.set_ylabel("z (m)"); axis.set_title("Stratified/Sobol collocation points"); axis.legend(fontsize=7,ncol=3)
    figure.savefig(path,dpi=180); plt.close(figure)


def _plot_property(path, config, stack):
    width=float(config["geometry"]["width_m"]); depth=float(config["geometry"]["depth_m"])
    x=np.linspace(-width/2,width/2,101); z=np.linspace(0,depth,201); xx,zz=np.meshgrid(x,z); E,_=stack.properties_numpy(zz)
    _contour(path,x,z,E/1e6,"Layer modulus map","E (MPa)",stack.interfaces_m,cmap="viridis")


def _plot_scatter(path, pinn, fem, mask):
    figure, axes=plt.subplots(2,4,figsize=(13,6.2),constrained_layout=True)
    pfields=np.column_stack([pinn["displacement_m"],pinn["strain"],pinn["stress_pa"]]); ffields=np.column_stack([fem["displacement_m"],fem["strain"],fem["stress_pa"]])
    for axis,index,name in zip(axes.ravel(),range(8),FIELD_NAMES):
        x=ffields[mask,index]; y=pfields[mask,index]; axis.scatter(x,y,s=4,alpha=.35)
        low=min(np.min(x),np.min(y)); high=max(np.max(x),np.max(y)); axis.plot([low,high],[low,high],"k--",lw=.8); axis.set_title(name); axis.set_xlabel("FEM"); axis.set_ylabel("PINN")
    figure.savefig(path,dpi=180); plt.close(figure)


def evaluate(config_path: Path, run_dir: Path, output_dir: Path) -> dict:
    config=load_config(config_path); output_dir.mkdir(parents=True,exist_ok=True)
    stack=stack_from_config(config); scales=Scales.from_config(config)
    dtype=torch.float64 if config["training"].get("precision","float64")=="float64" else torch.float32
    device=torch.device(config["training"].get("device","cpu")); model=_load_model(config,run_dir/"best_model.pt",stack,dtype,device)
    x,z,points=_grid(config,stack); pinn=evaluate_pinn_points(model,points,stack,scales,dtype,device,residual=True)
    fem_solution=solve(config,stack); save_solution(fem_solution,output_dir/"fem_benchmark.npz"); fem=evaluate_fem_points(fem_solution,stack,points)
    width=float(config["geometry"]["width_m"]); depth=float(config["geometry"]["depth_m"]); loading=config["loading"]
    edge_buffer=float(config["evaluation"]["contact_edge_exclusion_m"]); interface_buffer=float(config["evaluation"]["interface_exclusion_m"]); corner_buffer=float(config["evaluation"]["corner_exclusion_m"])
    contact_edges=np.asarray([float(loading.get("center_m",0))-float(loading["contact_half_width_m"]),float(loading.get("center_m",0))+float(loading["contact_half_width_m"])])
    mask=np.ones(len(points),dtype=bool)
    for edge in contact_edges: mask &= np.abs(points[:,0]-edge)>edge_buffer
    for interface in stack.interfaces_m: mask &= np.abs(points[:,1]-interface)>interface_buffer
    mask &= ~((np.abs(np.abs(points[:,0])-width/2)<corner_buffer)&((points[:,1]<corner_buffer)|(depth-points[:,1]<corner_buffer)))
    pfields=np.column_stack([pinn["displacement_m"],pinn["strain"],pinn["stress_pa"]]); ffields=np.column_stack([fem["displacement_m"],fem["strain"],fem["stress_pa"]])
    field_metrics={}
    for index,name in enumerate(FIELD_NAMES):
        scale=np.percentile(np.abs(ffields[mask,index]),95)
        field_metrics[name]=_metrics(pfields[mask,index],ffields[mask,index],scale)

    validation=generate_collocation(config,stack,scales,seed=int(config["experiment"]["seed"])+991,validation=True)
    weights={key:float(config["training"]["stages"][-1]["weights"].get(key,0)) for key in ("equilibrium","surface","bottom","sides","interface_u","interface_t","force")}
    validation_losses=compute_losses(model,validation,config,stack,scales,weights,dtype=dtype,device=device).scalar_log()
    # Strong equilibrium is an interior equation. Boundary rows are retained in
    # maps but excluded from its summary, just as interface points are excluded.
    grid_dx = width / max(len(x) - 1, 1)
    grid_dz = depth / max(len(z) - 1, 1)
    pde_mask = mask & (points[:, 1] > 0.5 * grid_dz) & (points[:, 1] < depth - 0.5 * grid_dz)
    pde_mask &= np.abs(points[:, 0]) < width / 2 - 0.5 * grid_dx
    eq=np.abs(pinn["equilibrium_star"][pde_mask]); percentiles={str(q):float(np.percentile(eq,q)) for q in (50,90,95,99)}

    # Surface comparison is evaluated independently from training points.
    surface_x=np.linspace(-width/2,width/2,401); surface_points=np.column_stack([surface_x,np.zeros_like(surface_x)])
    surface_pinn=evaluate_pinn_points(model,surface_points,stack,scales,dtype,device)["displacement_m"][:,1]
    surface_fem=evaluate_fem_points(fem_solution,stack,surface_points)["displacement_m"][:,1]
    surface_metrics=_metrics(surface_pinn,surface_fem,max(np.max(np.abs(surface_fem)),1e-30))
    max_index=int(np.argmax(surface_pinn))

    interfaces=[]
    for index,(minus,plus) in enumerate(zip(validation.interfaces_minus,validation.interfaces_plus)):
        residuals=interface_residuals(model,torch.tensor(minus,dtype=dtype,device=device,requires_grad=True),torch.tensor(plus,dtype=dtype,device=device,requires_grad=True),index,stack,scales)
        interfaces.append({"interface":index,"depth_m":float(stack.interfaces_m[index]),**{key+"_rmse_star":float(torch.sqrt(torch.mean(value.square())).detach()) for key,value in residuals.items()},**{key+"_max_star":float(torch.max(torch.abs(value)).detach()) for key,value in residuals.items()}})

    metrics={"pde":{"equilibrium_rmse_star":float(np.sqrt(np.mean(eq**2))),"equilibrium_max_star":float(np.max(eq)),"equilibrium_percentiles_star":percentiles,"validation_losses":validation_losses,"numerical_applied_load_n_per_m":numerical_applied_load_n_per_m(loading),"exact_applied_load_n_per_m":exact_cosine_load_n_per_m(loading)},"fem":{"applied_load_n_per_m":fem_solution.applied_load_n_per_m,"reaction_n_per_m":fem_solution.reaction_n_per_m,"force_imbalance_fraction":abs(fem_solution.applied_load_n_per_m+fem_solution.reaction_n_per_m)/abs(fem_solution.applied_load_n_per_m),"free_residual_relative":fem_solution.free_residual_relative},"benchmark_fields":field_metrics,"surface":{"metrics":surface_metrics,"pinn_max_vertical_displacement_m":float(np.max(surface_pinn)),"pinn_max_location_m":float(surface_x[max_index]),"fem_max_vertical_displacement_m":float(np.max(surface_fem)),"fem_max_location_m":float(surface_x[int(np.argmax(surface_fem))])},"interfaces":interfaces,"comparison_exclusion_count":int(np.sum(~mask)),"comparison_inclusion_count":int(np.sum(mask)),"fem_fields_used_in_training":False}

    shape=(len(z),len(x)); figures=output_dir/"figures"; figures.mkdir(exist_ok=True)
    _plot_geometry(figures/"domain_geometry_boundary_conditions.png",config,stack); _plot_collocation(figures/"collocation_distribution.png",validation,stack,scales); _plot_property(figures/"layer_property_map.png",config,stack)
    _contour(figures/"ux_contour.png",x,z,pinn["displacement_m"][:,0].reshape(shape)*1e3,"PINN horizontal displacement","u_x (mm)",stack.interfaces_m)
    _contour(figures/"uz_contour.png",x,z,pinn["displacement_m"][:,1].reshape(shape)*1e3,"PINN vertical displacement","u_z (mm, downward positive)",stack.interfaces_m)
    for index,name,label in [(0,"sxx","σxx (kPa)"),(1,"szz","σzz (kPa)"),(2,"txz","τxz (kPa)")]: _contour(figures/f"{name}_contour.png",x,z,pinn["stress_pa"][:,index].reshape(shape)/1e3,f"PINN {name}",label,stack.interfaces_m)
    for index,name,label in [(0,"exx","εxx"),(1,"ezz","εzz"),(2,"gamma_xz","γxz")]: _contour(figures/f"{name}_contour.png",x,z,pinn["strain"][:,index].reshape(shape),f"PINN {name}",label,stack.interfaces_m)
    for index,name in enumerate(("rx","rz")): _contour(figures/f"equilibrium_{name}.png",x,z,np.abs(pinn["equilibrium_star"][:,index]).reshape(shape),f"Absolute equilibrium residual {name}","dimensionless residual",stack.interfaces_m,cmap="magma")
    figure,axis=plt.subplots(figsize=(7,4),constrained_layout=True); axis.plot(surface_x,surface_pinn*1e3,label="PINN"); axis.plot(surface_x,surface_fem*1e3,"--",label="independent FEM"); axis.invert_yaxis(); axis.set_xlabel("x (m)"); axis.set_ylabel("u_z (mm; downward plotted down)"); axis.set_title("Surface deflection"); axis.legend(); figure.savefig(figures/"surface_deflection_comparison.png",dpi=180); plt.close(figure)
    _plot_scatter(figures/"pinn_vs_fem_scatter.png",pinn,fem,mask)
    if interfaces:
        frame=pd.DataFrame(interfaces); frame.to_csv(output_dir/"interface_jumps.csv",index=False); figure,axis=plt.subplots(figsize=(8,4),constrained_layout=True); columns=[c for c in frame if c.endswith("rmse_star")]; frame.set_index("depth_m")[columns].plot(kind="bar",ax=axis); axis.set_yscale("log"); axis.set_ylabel("dimensionless RMSE"); axis.set_title("One-sided interface jumps"); figure.savefig(figures/"interface_jump_plot.png",dpi=180); plt.close(figure)
    # Boundary residual summary and convergence history.
    boundary_keys=[k for k in validation_losses if k.endswith("_normalized") and any(term in k for term in ("surface","bottom","sides"))]; figure,axis=plt.subplots(figsize=(6,4),constrained_layout=True); axis.bar([k.replace("_normalized","") for k in boundary_keys],[validation_losses[k] for k in boundary_keys]); axis.set_yscale("log"); axis.set_title("Fixed validation boundary residual losses"); figure.savefig(figures/"boundary_residuals.png",dpi=180); plt.close(figure)
    convergence_path=run_dir/"convergence.csv"
    if convergence_path.exists():
        history=pd.read_csv(convergence_path); columns=[c for c in history if c.startswith("validation_") and c.endswith("_weighted")]; figure,axis=plt.subplots(figsize=(8,4.5),constrained_layout=True)
        for column in columns: axis.plot(history["global_epoch"],history[column],label=column.replace("validation_","").replace("_weighted",""))
        axis.set_yscale("log"); axis.set_xlabel("epoch"); axis.set_ylabel("weighted validation contribution"); axis.set_title("PINN convergence by loss component"); axis.legend(ncol=2,fontsize=7); figure.savefig(figures/"convergence_history.png",dpi=180); plt.close(figure)
    np.savez_compressed(output_dir/"comparison_fields.npz",points_m=points,comparison_mask=mask,pinn_displacement_m=pinn["displacement_m"],pinn_strain=pinn["strain"],pinn_stress_pa=pinn["stress_pa"],pinn_equilibrium_star=pinn["equilibrium_star"],fem_displacement_m=fem["displacement_m"],fem_strain=fem["strain"],fem_stress_pa=fem["stress_pa"],surface_x_m=surface_x,surface_pinn_uz_m=surface_pinn,surface_fem_uz_m=surface_fem)
    (output_dir/"metrics.json").write_text(json.dumps(metrics,indent=2,allow_nan=True),encoding="utf-8")
    return metrics


def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument("--config",type=Path,required=True); parser.add_argument("--run-dir",type=Path,required=True); parser.add_argument("--output",type=Path,required=True); args=parser.parse_args(); print(json.dumps(evaluate(args.config,args.run_dir,args.output),indent=2))


if __name__=="__main__": main()
