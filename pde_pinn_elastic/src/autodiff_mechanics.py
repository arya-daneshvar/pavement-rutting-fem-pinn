from __future__ import annotations

from dataclasses import dataclass

import torch

from .materials import ElasticLayer
from .nondimensional import Scales


def _gradient(value: torch.Tensor, coordinates: torch.Tensor, *, create_graph: bool = True) -> torch.Tensor:
    return torch.autograd.grad(
        value,
        coordinates,
        grad_outputs=torch.ones_like(value),
        create_graph=create_graph,
        retain_graph=True,
    )[0]


@dataclass
class MechanicsFields:
    coordinates_star: torch.Tensor
    displacement_star: torch.Tensor
    strain_star: torch.Tensor
    stress_star: torch.Tensor

    @property
    def ux(self): return self.displacement_star[:, 0:1]
    @property
    def uz(self): return self.displacement_star[:, 1:2]
    @property
    def exx(self): return self.strain_star[:, 0:1]
    @property
    def ezz(self): return self.strain_star[:, 1:2]
    @property
    def gamma_xz(self): return self.strain_star[:, 2:3]
    @property
    def sxx(self): return self.stress_star[:, 0:1]
    @property
    def szz(self): return self.stress_star[:, 1:2]
    @property
    def txz(self): return self.stress_star[:, 2:3]


def displacement_strain_stress(
    model,
    coordinates_star: torch.Tensor,
    layer: ElasticLayer,
    scales: Scales,
    *,
    create_graph: bool = True,
    layer_index: int = 0,
) -> MechanicsFields:
    if not coordinates_star.requires_grad:
        coordinates_star = coordinates_star.detach().clone().requires_grad_(True)
    u = model.forward_layer(coordinates_star, layer_index)
    grad_ux = _gradient(u[:, 0:1], coordinates_star, create_graph=create_graph)
    grad_uz = _gradient(u[:, 1:2], coordinates_star, create_graph=create_graph)
    exx = grad_ux[:, 0:1]
    ezz = grad_uz[:, 1:2]
    gamma = grad_ux[:, 1:2] + grad_uz[:, 0:1]
    strain = torch.cat([exx, ezz, gamma], dim=1)

    E_hat = layer.E_pa / scales.modulus_pa
    mu_hat = E_hat / (2.0 * (1.0 + layer.nu))
    lam_hat = E_hat * layer.nu / ((1.0 + layer.nu) * (1.0 - 2.0 * layer.nu))
    trace = exx + ezz
    sxx = 2.0 * mu_hat * exx + lam_hat * trace
    szz = 2.0 * mu_hat * ezz + lam_hat * trace
    txz = mu_hat * gamma
    return MechanicsFields(coordinates_star, u, strain, torch.cat([sxx, szz, txz], dim=1))


def equilibrium_residual(fields: MechanicsFields, body_force_star: torch.Tensor | None = None) -> torch.Tensor:
    dsxx = _gradient(fields.sxx, fields.coordinates_star)
    dszz = _gradient(fields.szz, fields.coordinates_star)
    dtxz = _gradient(fields.txz, fields.coordinates_star)
    residual = torch.cat(
        [dsxx[:, 0:1] + dtxz[:, 1:2], dtxz[:, 0:1] + dszz[:, 1:2]], dim=1
    )
    if body_force_star is not None:
        residual = residual + body_force_star
    return residual


def dimensional_fields(fields: MechanicsFields, scales: Scales) -> dict[str, torch.Tensor]:
    return {
        "coordinates_m": fields.coordinates_star * scales.length_m,
        "displacement_m": fields.displacement_star * scales.displacement_m,
        "strain": fields.strain_star * (scales.displacement_m / scales.length_m),
        "stress_pa": fields.stress_star * scales.stress_pa,
    }
