from __future__ import annotations

import torch

from .autodiff_mechanics import displacement_strain_stress
from .materials import LayerStack
from .nondimensional import Scales


def interface_residuals(
    model,
    points_minus: torch.Tensor,
    points_plus: torch.Tensor,
    interface_index: int,
    stack: LayerStack,
    scales: Scales,
) -> dict[str, torch.Tensor]:
    above, below = stack.one_sided_layers(interface_index)
    fields_above = displacement_strain_stress(
        model, points_minus, above, scales, layer_index=interface_index
    )
    fields_below = displacement_strain_stress(
        model, points_plus, below, scales, layer_index=interface_index + 1
    )
    return {
        "interface_ux": fields_above.ux - fields_below.ux,
        "interface_uz": fields_above.uz - fields_below.uz,
        "interface_szz": fields_above.szz - fields_below.szz,
        "interface_txz": fields_above.txz - fields_below.txz,
    }
