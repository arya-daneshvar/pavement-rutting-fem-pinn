from __future__ import annotations

from dataclasses import dataclass

import torch


def gradient(value: torch.Tensor, coordinates: torch.Tensor) -> torch.Tensor:
    return torch.autograd.grad(
        value, coordinates, torch.ones_like(value), create_graph=True, retain_graph=True
    )[0]


@dataclass
class Fields:
    coordinates_star: torch.Tensor
    displacement_star: torch.Tensor
    strain_star: torch.Tensor
    stress_star: torch.Tensor
    constitutive_residual: torch.Tensor


def fields(model, coordinates_star: torch.Tensor, layer_index: int, config: dict) -> Fields:
    if not coordinates_star.requires_grad:
        coordinates_star = coordinates_star.detach().clone().requires_grad_(True)
    prediction = model.forward_layer(coordinates_star, layer_index)
    displacement = prediction[:, 0:2]
    grad_ux = gradient(displacement[:, 0:1], coordinates_star)
    grad_uz = gradient(displacement[:, 1:2], coordinates_star)
    strain = torch.cat(
        [grad_ux[:, 0:1], grad_uz[:, 1:2], grad_ux[:, 1:2] + grad_uz[:, 0:1]], dim=1
    )
    material = config["materials"][layer_index]
    E_hat = float(material["E_mpa"]) / float(config["scales"]["modulus_mpa"])
    nu = float(material["nu"])
    mu = E_hat / (2.0 * (1.0 + nu))
    lam = E_hat * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    trace = strain[:, 0:1] + strain[:, 1:2]
    constitutive = torch.cat(
        [2*mu*strain[:,0:1]+lam*trace, 2*mu*strain[:,1:2]+lam*trace, mu*strain[:,2:3]], dim=1
    )
    if model.formulation == "mixed":
        stress = prediction[:, 2:5]
        residual = stress - constitutive
    else:
        stress = constitutive
        residual = torch.zeros_like(stress)
    return Fields(coordinates_star, displacement, strain, stress, residual)


def equilibrium(current: Fields) -> torch.Tensor:
    dsxx = gradient(current.stress_star[:, 0:1], current.coordinates_star)
    dszz = gradient(current.stress_star[:, 1:2], current.coordinates_star)
    dtxz = gradient(current.stress_star[:, 2:3], current.coordinates_star)
    return torch.cat([dsxx[:,0:1]+dtxz[:,1:2], dtxz[:,0:1]+dszz[:,1:2]], dim=1)
