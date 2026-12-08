from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .autodiff_mechanics import displacement_strain_stress, equilibrium_residual
from .boundary_conditions import cosine_pressure_torch, exact_cosine_load_n_per_m
from .collocation import CollocationSet
from .interface_conditions import interface_residuals
from .materials import LayerStack
from .nondimensional import Scales


def mse(value: torch.Tensor) -> torch.Tensor:
    if value.numel() == 0:
        return torch.zeros((), dtype=value.dtype, device=value.device)
    return torch.mean(torch.square(value))


@dataclass
class LossBundle:
    total: torch.Tensor
    components: dict[str, torch.Tensor]
    weights: dict[str, float]
    raw_scales: dict[str, float]
    diagnostics: dict[str, torch.Tensor]

    def scalar_log(self) -> dict[str, float]:
        row: dict[str, float] = {"loss_total": float(self.total.detach())}
        for key, value in self.components.items():
            normalized = float(value.detach())
            weight = float(self.weights.get(key, 0.0))
            row[f"{key}_normalized"] = normalized
            row[f"{key}_raw"] = normalized * float(self.raw_scales.get(key, 1.0))
            row[f"{key}_weight"] = weight
            row[f"{key}_weighted"] = weight * normalized
        for key, value in self.diagnostics.items():
            row[key] = float(value.detach())
        return row


def _tensor(values: np.ndarray, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(values, dtype=dtype, device=device).detach().clone().requires_grad_(True)


def _side_fields(model, points_np, stack, scales, dtype, device):
    z_m = points_np[:, 1] * scales.length_m
    indices = stack.layer_index(z_m)
    pieces = []
    for layer_index, layer in enumerate(stack.layers):
        selected = np.flatnonzero(indices == layer_index)
        if selected.size:
            points = _tensor(points_np[selected], dtype, device)
            fields = displacement_strain_stress(
                model, points, layer, scales, layer_index=layer_index
            )
            pieces.append((selected, fields))
    return pieces


def _side_component_mse(pieces, attribute: str) -> torch.Tensor:
    values = [getattr(fields, attribute) for _, fields in pieces]
    return mse(torch.cat(values, dim=0)) if values else torch.zeros(())


def _vertical_side_reaction_star(model, side_np, sign, stack, scales, dtype, device):
    total = torch.zeros((), dtype=dtype, device=device)
    z_m = side_np[:, 1] * scales.length_m
    for layer_index, layer in enumerate(stack.layers):
        mask = (z_m >= layer.top_m) & (z_m <= layer.bottom_m)
        selected = side_np[mask]
        if len(selected) < 2:
            continue
        order = np.argsort(selected[:, 1])
        points = _tensor(selected[order], dtype, device)
        fields = displacement_strain_stress(model, points, layer, scales, layer_index=layer_index)
        total = total + sign * torch.trapezoid(fields.txz[:, 0], points[:, 1])
    return total


def compute_losses(
    model,
    collocation: CollocationSet,
    config: dict,
    stack: LayerStack,
    scales: Scales,
    weights: dict[str, float],
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> LossBundle:
    eq_x_values = []
    eq_z_values = []
    for layer_index, (layer, values) in enumerate(zip(stack.layers, collocation.interior)):
        points = _tensor(values, dtype, device)
        fields = displacement_strain_stress(model, points, layer, scales, layer_index=layer_index)
        residual = equilibrium_residual(fields)
        eq_x_values.append(residual[:, 0:1])
        eq_z_values.append(residual[:, 1:2])
    eq_x = torch.cat(eq_x_values, dim=0)
    eq_z = torch.cat(eq_z_values, dim=0)

    top = stack.layers[0]
    loaded_points = _tensor(collocation.loaded_surface, dtype, device)
    loaded_fields = displacement_strain_stress(model, loaded_points, top, scales, layer_index=0)
    x_loaded_m = loaded_points[:, 0:1] * scales.length_m
    pressure_star = cosine_pressure_torch(x_loaded_m, config["loading"]) / scales.stress_pa
    unloaded_points = _tensor(collocation.unloaded_surface, dtype, device)
    unloaded_fields = displacement_strain_stress(model, unloaded_points, top, scales, layer_index=0)

    bottom_points = _tensor(collocation.bottom, dtype, device)
    bottom_fields = displacement_strain_stress(
        model, bottom_points, stack.layers[-1], scales, layer_index=len(stack.layers) - 1
    )
    left_pieces = _side_fields(model, collocation.left, stack, scales, dtype, device)
    right_pieces = _side_fields(model, collocation.right, stack, scales, dtype, device)

    jump_values: dict[str, list[torch.Tensor]] = {
        "interface_ux": [], "interface_uz": [], "interface_szz": [], "interface_txz": []
    }
    for index, (minus_np, plus_np) in enumerate(
        zip(collocation.interfaces_minus, collocation.interfaces_plus)
    ):
        jumps = interface_residuals(
            model,
            _tensor(minus_np, dtype, device),
            _tensor(plus_np, dtype, device),
            index,
            stack,
            scales,
        )
        for key, value in jumps.items():
            jump_values[key].append(value)

    interface_ux = torch.cat(jump_values["interface_ux"], dim=0) if jump_values["interface_ux"] else torch.zeros((0, 1), dtype=dtype, device=device)
    interface_uz = torch.cat(jump_values["interface_uz"], dim=0) if jump_values["interface_uz"] else torch.zeros((0, 1), dtype=dtype, device=device)
    interface_szz = torch.cat(jump_values["interface_szz"], dim=0) if jump_values["interface_szz"] else torch.zeros((0, 1), dtype=dtype, device=device)
    interface_txz = torch.cat(jump_values["interface_txz"], dim=0) if jump_values["interface_txz"] else torch.zeros((0, 1), dtype=dtype, device=device)

    force_points = _tensor(collocation.force_bottom, dtype, device)
    force_bottom_fields = displacement_strain_stress(
        model, force_points, stack.layers[-1], scales, layer_index=len(stack.layers) - 1
    )
    bottom_reaction_star = torch.trapezoid(force_bottom_fields.szz[:, 0], force_points[:, 0])
    left_reaction_star = _vertical_side_reaction_star(
        model, collocation.force_left, -1.0, stack, scales, dtype, device
    )
    right_reaction_star = _vertical_side_reaction_star(
        model, collocation.force_right, 1.0, stack, scales, dtype, device
    )
    applied_load_star = exact_cosine_load_n_per_m(config["loading"]) / scales.force_scale_n_per_m
    force_imbalance_star = bottom_reaction_star + left_reaction_star + right_reaction_star + applied_load_star

    components = {
        "equilibrium": mse(eq_x) + mse(eq_z),
        "surface": mse(loaded_fields.szz + pressure_star) + mse(loaded_fields.txz)
        + mse(unloaded_fields.szz) + mse(unloaded_fields.txz),
        "bottom": mse(bottom_fields.ux) + mse(bottom_fields.uz),
        "sides": _side_component_mse(left_pieces, "ux") + _side_component_mse(right_pieces, "ux")
        + _side_component_mse(left_pieces, "txz") + _side_component_mse(right_pieces, "txz"),
        "interface_u": mse(interface_ux) + mse(interface_uz),
        "interface_t": mse(interface_szz) + mse(interface_txz),
        "force": torch.square(force_imbalance_star),
    }
    total = sum(float(weights.get(key, 0.0)) * value for key, value in components.items())
    raw_scales = {
        "equilibrium": scales.equilibrium_scale_pa_per_m ** 2,
        "surface": scales.stress_pa ** 2,
        "bottom": scales.displacement_m ** 2,
        "sides": max(scales.displacement_m ** 2, scales.stress_pa ** 2),
        "interface_u": scales.displacement_m ** 2,
        "interface_t": scales.stress_pa ** 2,
        "force": scales.force_scale_n_per_m ** 2,
    }
    diagnostics = {
        "eq_x_rmse_star": torch.sqrt(mse(eq_x)),
        "eq_z_rmse_star": torch.sqrt(mse(eq_z)),
        "interface_ux_rmse_star": torch.sqrt(mse(interface_ux)),
        "interface_uz_rmse_star": torch.sqrt(mse(interface_uz)),
        "interface_szz_rmse_star": torch.sqrt(mse(interface_szz)),
        "interface_txz_rmse_star": torch.sqrt(mse(interface_txz)),
        "force_imbalance_star": force_imbalance_star,
        "force_imbalance_fraction": torch.abs(force_imbalance_star) / max(abs(applied_load_star), 1e-12),
        "bottom_reaction_star": bottom_reaction_star,
        "left_vertical_reaction_star": left_reaction_star,
        "right_vertical_reaction_star": right_reaction_star,
    }
    return LossBundle(total, components, dict(weights), raw_scales, diagnostics)
