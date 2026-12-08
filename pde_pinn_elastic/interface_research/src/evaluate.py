from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/pde_pinn_interface_matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

from pde_pinn_elastic.src.boundary_conditions import cosine_pressure_numpy, exact_cosine_load_n_per_m
from pde_pinn_elastic.src.fem_benchmark import evaluate_points as fem_evaluate
from pde_pinn_elastic.src.fem_benchmark import solve as fem_solve
from pde_pinn_elastic.src.materials import stack_from_config

from .collocation import generate
from .losses import compute, interface_values
from .mechanics import equilibrium, fields
from .models import TwoLayerPINN


FIELD_NAMES=("ux","uz","exx","ezz","gamma_xz","sxx","szz","txz")


def load_config(path:Path): return yaml.safe_load(path.read_text(encoding="utf-8"))


def scales(config):
    L=float(config["scales"]["length_m"]); sig=float(config["scales"]["stress_kpa"])*1e3; E=float(config["scales"]["modulus_mpa"])*1e6
    return L,sig,sig*L/E


def evaluate_pinn(model,points_m,config,residual=True):
    L,sig,U=scales(config); zi=float(config["geometry"]["interface_depth_m"]); points=np.asarray(points_m); layer_ids=(points[:,1]>=zi).astype(int)
    displacement=np.zeros((len(points),2)); strain=np.zeros((len(points),3)); stress=np.zeros((len(points),3)); eq=np.full((len(points),2),np.nan)
    for layer in (0,1):
        selected=np.flatnonzero(layer_ids==layer)
        if not len(selected): continue
        coordinates=torch.tensor(points[selected]/L,dtype=torch.float64,requires_grad=True); current=fields(model,coordinates,layer,config)
        displacement[selected]=current.displacement_star.detach().numpy()*U; strain[selected]=current.strain_star.detach().numpy()*U/L; stress[selected]=current.stress_star.detach().numpy()*sig
        if residual: eq[selected]=equilibrium(current).detach().numpy()
    return {"displacement_m":displacement,"strain":strain,"stress_pa":stress,"equilibrium_star":eq,"layer":layer_ids}


def metrics(predicted,reference,scale):
    error=predicted-reference; mae=float(np.mean(np.abs(error))); rmse=float(np.sqrt(np.mean(error**2))); mp,mr=np.mean(predicted),np.mean(reference); vp,vr=np.var(predicted),np.var(reference); cov=np.mean((predicted-mp)*(reference-mr)); corr=float(np.corrcoef(predicted,reference)[0,1]) if np.std(predicted)>0 and np.std(reference)>0 else float("nan"); ccc=float(2*cov/max(vp+vr+(mp-mr)**2,1e-30))
    return {"mae":mae,"rmse":rmse,"nrmse":rmse/max(float(scale),1e-30),"correlation":corr,"lin_ccc":ccc}


def fem_config(config):
    zi=float(config["geometry"]["interface_depth_m"]); H=float(config["geometry"]["depth_m"])
    return {"geometry":{"width_m":float(config["geometry"]["width_m"]),"depth_m":H},"materials":[{"name":"upper","thickness_m":zi,"E_mpa":float(config["materials"][0]["E_mpa"]),"nu":float(config["materials"][0]["nu"])},{"name":"lower","thickness_m":H-zi,"E_mpa":float(config["materials"][1]["E_mpa"]),"nu":float(config["materials"][1]["nu"])}],"loading":config["loading"],"fem":{"nx":int(config["benchmark"]["nx"]),"elements_per_layer":config["benchmark"]["elements_per_layer"]}}


def interface_diagnostics(model,config,x,method):
    L,sig,U=scales(config); zi=float(config["geometry"]["interface_depth_m"]); coordinates=torch.tensor(np.column_stack([x,np.full_like(x,zi)])/L,dtype=torch.float64,requires_grad=True); upper,lower,jumps=interface_values(model,coordinates,config,method)
    output={"x_m":x,"upper_ux":upper.displacement_star[:,0].detach().numpy(),"lower_ux":lower.displacement_star[:,0].detach().numpy(),"upper_uz":upper.displacement_star[:,1].detach().numpy(),"lower_uz":lower.displacement_star[:,1].detach().numpy(),"upper_szz":upper.stress_star[:,1].detach().numpy(),"lower_szz":lower.stress_star[:,1].detach().numpy(),"upper_txz":upper.stress_star[:,2].detach().numpy(),"lower_txz":lower.stress_star[:,2].detach().numpy()}
    for key,value in jumps.items():
        array=value.detach().numpy().ravel(); output[key]=array
        output[key+"_metrics"]={"rmse_star":float(np.sqrt(np.mean(array**2))),"max_star":float(np.max(np.abs(array))),"p90_star":float(np.percentile(np.abs(array),90)),"p95_star":float(np.percentile(np.abs(array),95)),"p99_star":float(np.percentile(np.abs(array),99))}
    return output


def plot_interface(path,data):
    figure,axes=plt.subplots(4,2,figsize=(11,12),constrained_layout=True); labels=[("ux","u_x/Uc"),("uz","u_z/Uc"),("szz","sigma_zz/p0"),("txz","tau_xz/p0")]
    for row,(name,label) in enumerate(labels):
        axes[row,0].plot(data["x_m"],data["upper_"+name],label="upper"); axes[row,0].plot(data["x_m"],data["lower_"+name],"--",label="lower"); axes[row,0].set_ylabel(label); axes[row,0].legend(); axes[row,1].plot(data["x_m"],data["interface_"+name]); axes[row,1].axhline(0,color="black",lw=.7); axes[row,1].set_ylabel("jump "+label)
    for axis in axes[-1]: axis.set_xlabel("x (m)")
    figure.suptitle("Exact shared-interface traces and pointwise jumps"); figure.savefig(path,dpi=180); plt.close(figure)


def plot_residuals(path,x,z_sets,eq_sets):
    figure,axes=plt.subplots(2,2,figsize=(11,7),constrained_layout=True)
    for layer in (0,1):
        for component in (0,1):
            image=axes[layer,component].contourf(x,z_sets[layer],np.abs(eq_sets[layer][:,:,component]),levels=35,cmap="magma"); axes[layer,component].invert_yaxis(); axes[layer,component].set_title(f"layer {layer+1} |r_{'x' if component==0 else 'z'}*|"); axes[layer,component].set_xlabel("x (m)"); axes[layer,component].set_ylabel("z (m)"); figure.colorbar(image,ax=axes[layer,component])
    figure.savefig(path,dpi=180); plt.close(figure)


def evaluate(run_dir:Path,output:Path|None=None):
    output=output or run_dir; output.mkdir(parents=True,exist_ok=True); config=load_config(run_dir/"effective_config.yaml"); model=TwoLayerPINN(config).to(dtype=torch.float64); model.load_state_dict(torch.load(run_dir/"best_model.pt",map_location="cpu",weights_only=False)["model_state"]); model.eval()
    width=float(config["geometry"]["width_m"]); H=float(config["geometry"]["depth_m"]); zi=float(config["geometry"]["interface_depth_m"]); epsilon=float(config["interface"]["pde_margin_m"]); nx=int(config["benchmark"]["grid_nx"]); nz=config["benchmark"]["grid_nz_per_layer"]; x=np.linspace(-width/2,width/2,nx); z_sets=[np.linspace(0,zi-epsilon,int(nz[0])),np.linspace(zi+epsilon,H,int(nz[1]))]
    point_sets=[]; eq_sets=[]
    for z in z_sets:
        xx,zz=np.meshgrid(x,z); points=np.column_stack([xx.ravel(),zz.ravel()]); point_sets.append(points)
    points=np.vstack(point_sets); pinn=evaluate_pinn(model,points,config); fem_cfg=fem_config(config); stack=stack_from_config(fem_cfg); fem_solution=fem_solve(fem_cfg,stack); fem=fem_evaluate(fem_solution,stack,points)
    offset=0
    for layer,z in enumerate(z_sets):
        count=len(x)*len(z); eq_sets.append(pinn["equilibrium_star"][offset:offset+count].reshape(len(z),len(x),2)); offset+=count
    edge=float(config["benchmark"]["contact_edge_exclusion_m"]); ib=float(config["benchmark"]["interface_exclusion_m"]); cb=float(config["benchmark"]["corner_exclusion_m"]); contact=float(config["loading"]["contact_half_width_m"])
    base_mask=np.ones(len(points),dtype=bool)
    for ce in (-contact,contact): base_mask&=np.abs(points[:,0]-ce)>edge
    base_mask&=np.abs(points[:,1]-zi)>ib; base_mask&=~((np.abs(np.abs(points[:,0])-width/2)<cb)&((points[:,1]<cb)|(H-points[:,1]<cb)))
    pflat=np.column_stack([pinn["displacement_m"],pinn["strain"],pinn["stress_pa"]]); fflat=np.column_stack([fem["displacement_m"],fem["strain"],fem["stress_pa"]]); benchmark={}; layer_metrics={}
    for layer in (0,1):
        mask=base_mask&(pinn["layer"]==layer); layer_metrics[str(layer)]={}
        for index,name in enumerate(FIELD_NAMES): layer_metrics[str(layer)][name]=metrics(pflat[mask,index],fflat[mask,index],np.percentile(np.abs(fflat[mask,index]),95))
    for index,name in enumerate(FIELD_NAMES): benchmark[name]=metrics(pflat[base_mask,index],fflat[base_mask,index],np.percentile(np.abs(fflat[base_mask,index]),95))
    pde={}
    for layer in (0,1):
        values=np.abs(pinn["equilibrium_star"][pinn["layer"]==layer]); pde[str(layer)]={"rx_rmse":float(np.sqrt(np.mean(values[:,0]**2))),"rz_rmse":float(np.sqrt(np.mean(values[:,1]**2))),"combined_rmse":float(np.sqrt(np.mean(values**2))),"max":float(np.max(values)),**{f"p{q}":float(np.percentile(values,q)) for q in (90,95,99)}}
    ix=np.linspace(-width/2,width/2,1001); exact=interface_diagnostics(model,config,ix,"exact"); paired=interface_diagnostics(model,config,ix,"paired")
    validation=generate(config,int(config["experiment"]["seed"])+900001,validation=True); loss=compute(model,validation,config,torch.float64,torch.device("cpu"))
    sx=np.linspace(-width/2,width/2,4097); surface_points=np.column_stack([sx,np.zeros_like(sx)]); surface_fields=evaluate_pinn(model,surface_points,config,residual=False); predicted_surface_load=float(np.trapz(-surface_fields["stress_pa"][:,1],sx)); prescribed=exact_cosine_load_n_per_m(config["loading"])
    fem_surface=fem_evaluate(fem_solution,stack,surface_points)["displacement_m"][:,1]; pinn_surface=surface_fields["displacement_m"][:,1]
    result={"run":_read(run_dir/"run_manifest.json"),"pde_by_layer":pde,"interface_exact":{key:value for key,value in exact.items() if key.endswith("_metrics")},"interface_paired":{key:value for key,value in paired.items() if key.endswith("_metrics")},"force":{"prescribed_load_n_per_m":prescribed,"predicted_surface_load_n_per_m":predicted_surface_load,"surface_traction_error_fraction":abs(predicted_surface_load-prescribed)/prescribed,"vertical_imbalance_fraction":float(loss.diagnostics["vertical_force_imbalance_fraction"].detach()),"vertical_imbalance_star":float(loss.diagnostics["vertical_force_imbalance_star"].detach()),"horizontal_imbalance_star":float(loss.diagnostics["horizontal_force_imbalance_star"].detach()),"fem_force_imbalance_fraction":abs(fem_solution.applied_load_n_per_m+fem_solution.reaction_n_per_m)/prescribed},"boundary":{"surface_loss":float(loss.components["surface"].detach()),"side_loss":float(loss.components["side_boundary"].detach()),"displacement_loss":float(loss.components["displacement_boundary"].detach())},"benchmark_combined":benchmark,"benchmark_by_layer":layer_metrics,"surface_deflection":metrics(pinn_surface,fem_surface,np.max(np.abs(fem_surface))),"maximum_surface_uz":{"pinn_m":float(np.max(pinn_surface)),"fem_m":float(np.max(fem_surface)),"pinn_x_m":float(sx[np.argmax(pinn_surface)]),"fem_x_m":float(sx[np.argmax(fem_surface)])},"uses_fem_fields_in_training":False}
    (output/"evaluation_metrics.json").write_text(json.dumps(result,indent=2,allow_nan=True),encoding="utf-8")
    interface_frame=pd.DataFrame({key:value for key,value in exact.items() if isinstance(value,np.ndarray)}); interface_frame.to_csv(output/"interface_profile.csv",index=False)
    figures=output/"figures"; figures.mkdir(exist_ok=True); plot_interface(figures/"interface_traces_and_jumps.png",exact); plot_residuals(figures/"layer_equilibrium_residuals.png",x,z_sets,eq_sets)
    figure,axis=plt.subplots(figsize=(7,4),constrained_layout=True); axis.plot(sx,pinn_surface*1e3,label="PINN"); axis.plot(sx,fem_surface*1e3,"--",label="FEM"); axis.invert_yaxis(); axis.set_xlabel("x (m)"); axis.set_ylabel("u_z (mm, downward plotted down)"); axis.legend(); axis.set_title("Surface deflection"); figure.savefig(figures/"surface_deflection.png",dpi=180); plt.close(figure)
    return result


def _read(path): return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--run-dir",type=Path,required=True); parser.add_argument("--output",type=Path); args=parser.parse_args(); result=evaluate(args.run_dir,args.output); print(json.dumps({"uz_nrmse":result["benchmark_combined"]["uz"]["nrmse"],"szz_nrmse":result["benchmark_combined"]["szz"]["nrmse"],"force":result["force"]["vertical_imbalance_fraction"],"interface_szz":result["interface_exact"]["interface_szz_metrics"]["rmse_star"]},indent=2))


if __name__=="__main__": main()
