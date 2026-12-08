from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from pde_pinn_elastic.src.boundary_conditions import cosine_pressure_torch, exact_cosine_load_n_per_m

from .collocation import Points
from .mechanics import equilibrium, fields


def mse(value: torch.Tensor) -> torch.Tensor:
    return torch.mean(value.square()) if value.numel() else value.new_zeros(())


def tensor(values: np.ndarray, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    return torch.tensor(values, dtype=dtype, device=device, requires_grad=True)


@dataclass
class LossResult:
    components: dict[str, torch.Tensor]
    interface_residuals: dict[str, torch.Tensor]
    diagnostics: dict[str, torch.Tensor]


def interface_values(model, coordinates: torch.Tensor, config: dict, method: str | None = None):
    method = method or str(config["interface"]["evaluation"])
    upper_coordinates = coordinates
    lower_coordinates = coordinates
    if method == "paired":
        epsilon_star = float(config["interface"]["epsilon_m"]) / float(config["scales"]["length_m"])
        upper_coordinates = coordinates.detach().clone(); upper_coordinates[:,1] -= epsilon_star; upper_coordinates.requires_grad_(True)
        lower_coordinates = coordinates.detach().clone(); lower_coordinates[:,1] += epsilon_star; lower_coordinates.requires_grad_(True)
    elif method != "exact":
        raise ValueError("interface evaluation must be exact or paired")
    upper = fields(model, upper_coordinates, 0, config)
    lower = fields(model, lower_coordinates, 1, config)
    residuals = {
        "interface_ux": upper.displacement_star[:,0:1]-lower.displacement_star[:,0:1],
        "interface_uz": upper.displacement_star[:,1:2]-lower.displacement_star[:,1:2],
        "interface_szz": upper.stress_star[:,1:2]-lower.stress_star[:,1:2],
        "interface_txz": upper.stress_star[:,2:3]-lower.stress_star[:,2:3],
    }
    return upper, lower, residuals


def _side_integrals(model, side_np: np.ndarray, side_sign: float, config, dtype, device):
    L=float(config["scales"]["length_m"]); interface=float(config["geometry"]["interface_depth_m"])/L
    vertical=side_np.new_zeros(()) if isinstance(side_np, torch.Tensor) else None
    vertical_t=torch.zeros((),dtype=dtype,device=device); horizontal_t=torch.zeros((),dtype=dtype,device=device)
    z=side_np[:,1]
    for layer_index,mask in enumerate((z<=interface,z>=interface)):
        selected=side_np[mask]
        if len(selected)<2: continue
        points=tensor(selected,dtype,device); current=fields(model,points,layer_index,config)
        vertical_t=vertical_t+side_sign*torch.trapezoid(current.stress_star[:,2],points[:,1])
        horizontal_t=horizontal_t+side_sign*torch.trapezoid(current.stress_star[:,0],points[:,1])
    return vertical_t,horizontal_t


def compute(model, points: Points, config: dict, dtype: torch.dtype, device: torch.device) -> LossResult:
    interior_fields=[]; eq=[]
    for layer_index, values in enumerate(points.interior):
        current=fields(model,tensor(values,dtype,device),layer_index,config)
        interior_fields.append(current); eq.append(equilibrium(current))
    top=fields(model,tensor(points.loaded,dtype,device),0,config)
    x_m=top.coordinates_star[:,0:1]*float(config["scales"]["length_m"])
    pressure=cosine_pressure_torch(x_m,config["loading"])/(float(config["scales"]["stress_kpa"])*1e3)
    unloaded=fields(model,tensor(points.unloaded,dtype,device),0,config)
    bottom=fields(model,tensor(points.bottom,dtype,device),1,config)
    side_fields=[]
    for side in points.sides:
        side_fields.append(tuple(fields(model,tensor(values,dtype,device),layer,config) for layer,values in enumerate(side)))
    _,_,jumps=interface_values(model,tensor(points.interface,dtype,device),config)

    surface=mse(top.stress_star[:,1:2]+pressure)+mse(top.stress_star[:,2:3])+mse(unloaded.stress_star[:,1:2])+mse(unloaded.stress_star[:,2:3])
    displacement_bc=mse(bottom.displacement_star)
    side_ux=[]; side_shear=[]
    for side in side_fields:
        for current in side:
            side_ux.append(current.displacement_star[:,0:1]); side_shear.append(current.stress_star[:,2:3])
    side_boundary=mse(torch.cat(side_ux))+mse(torch.cat(side_shear))
    outer=surface+displacement_bc+side_boundary

    force_bottom_points=tensor(points.force_bottom,dtype,device)
    force_bottom=fields(model,force_bottom_points,1,config)
    vertical_bottom=torch.trapezoid(force_bottom.stress_star[:,1],force_bottom_points[:,0])
    horizontal_bottom=torch.trapezoid(force_bottom.stress_star[:,2],force_bottom_points[:,0])
    vl,hl=_side_integrals(model,points.force_left,-1.0,config,dtype,device)
    vr,hr=_side_integrals(model,points.force_right,1.0,config,dtype,device)
    applied=exact_cosine_load_n_per_m(config["loading"])/(
        float(config["scales"]["stress_kpa"])*1e3*float(config["scales"]["length_m"])
    )
    vertical_imbalance=vertical_bottom+vl+vr+applied
    horizontal_imbalance=horizontal_bottom+hl+hr
    components={
        "upper_pde":mse(eq[0]), "lower_pde":mse(eq[1]), "outer_boundary":outer,
        "surface":surface, "displacement_boundary":displacement_bc,
        "side_boundary":side_boundary,
        "interface_u":mse(jumps["interface_ux"])+mse(jumps["interface_uz"]),
        "interface_t":mse(jumps["interface_szz"])+mse(jumps["interface_txz"]),
        "force":vertical_imbalance.square(),
        "upper_constitutive":mse(interior_fields[0].constitutive_residual),
        "lower_constitutive":mse(interior_fields[1].constitutive_residual),
    }
    diagnostics={
        "vertical_force_imbalance_star":vertical_imbalance,
        "vertical_force_imbalance_fraction":torch.abs(vertical_imbalance)/applied,
        "horizontal_force_imbalance_star":horizontal_imbalance,
        "bottom_vertical_reaction_star":vertical_bottom,
        "side_vertical_reaction_star":vl+vr,
        "upper_rx_rmse":torch.sqrt(mse(eq[0][:,0:1])), "upper_rz_rmse":torch.sqrt(mse(eq[0][:,1:2])),
        "lower_rx_rmse":torch.sqrt(mse(eq[1][:,0:1])), "lower_rz_rmse":torch.sqrt(mse(eq[1][:,1:2])),
        **{key+"_rmse":torch.sqrt(mse(value)) for key,value in jumps.items()},
        **{key+"_max":torch.max(torch.abs(value)) for key,value in jumps.items()},
    }
    return LossResult(components,jumps,diagnostics)


def weighted_total(result: LossResult, weights: dict[str,float], al_state=None):
    total=sum(float(weights.get(key,0.0))*value for key,value in result.components.items())
    if al_state is not None:
        # Remove fixed interface contributions if the stage supplied them; AL
        # owns those four constraints during this strategy.
        total=total-float(weights.get("interface_u",0.0))*result.components["interface_u"]
        total=total-float(weights.get("interface_t",0.0))*result.components["interface_t"]
        for key,residual in result.interface_residuals.items():
            total=total+al_state.multipliers[key]*torch.mean(residual)+0.5*al_state.rho[key]*mse(residual)
    return total
