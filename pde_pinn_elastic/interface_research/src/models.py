from __future__ import annotations

import torch
from torch import nn


class MLP(nn.Module):
    def __init__(self, output_dimension: int, hidden_layers: int, neurons: int):
        super().__init__()
        widths = [2] + [int(neurons)] * int(hidden_layers) + [int(output_dimension)]
        modules = []
        for index, (left, right) in enumerate(zip(widths[:-1], widths[1:])):
            linear = nn.Linear(left, right)
            nn.init.xavier_normal_(linear.weight)
            nn.init.zeros_(linear.bias)
            modules.append(linear)
            if index < len(widths) - 2:
                modules.append(nn.Tanh())
        self.layers = nn.Sequential(*modules)

    def forward(self, coordinates: torch.Tensor) -> torch.Tensor:
        return self.layers(coordinates)


class TwoLayerPINN(nn.Module):
    """Global or locally normalized two-subdomain elasticity network.

    The public coordinates are always physical coordinates divided by Lc.
    Local coordinate transforms occur inside ``forward_layer``, so automatic
    differentiation retains the exact chain-rule factors.
    """

    def __init__(self, config: dict):
        super().__init__()
        model = config["model"]
        self.formulation = str(model["formulation"])
        self.architecture = str(model["architecture"])
        self.hard_boundaries = bool(model.get("hard_boundaries", True))
        self.shared_trace = bool(model.get("shared_trace", False))
        self.output_dimension = 2 if self.formulation == "displacement" else 5
        count = 1 if self.architecture == "global" else 2
        self.networks = nn.ModuleList(
            [MLP(self.output_dimension, model["hidden_layers"], model["neurons"]) for _ in range(count)]
        )
        self.trace_network = (
            MLP(2, int(model.get("trace_hidden_layers", 2)), int(model.get("trace_neurons", 24)))
            if self.shared_trace else None
        )
        geometry = config["geometry"]
        scales = config["scales"]
        self.length_m = float(scales["length_m"])
        self.width_star = float(geometry["width_m"]) / self.length_m
        self.depth_star = float(geometry["depth_m"]) / self.length_m
        self.interface_star = float(geometry["interface_depth_m"]) / self.length_m
        self.layer_bounds_star = ((0.0, self.interface_star), (self.interface_star, self.depth_star))

    def _input(self, coordinates_star: torch.Tensor, layer_index: int) -> torch.Tensor:
        x = 2.0 * coordinates_star[:, 0:1] / self.width_star
        if self.architecture == "global":
            z = 2.0 * coordinates_star[:, 1:2] / self.depth_star - 1.0
        else:
            top, bottom = self.layer_bounds_star[layer_index]
            z = 2.0 * (coordinates_star[:, 1:2] - top) / (bottom - top) - 1.0
        return torch.cat([x, z], dim=1)

    @staticmethod
    def _symmetric_output(network: nn.Module, local: torch.Tensor) -> torch.Tensor:
        mirrored = torch.cat([-local[:, 0:1], local[:, 1:2]], dim=1)
        direct = network(local)
        reflected = network(mirrored)
        # ux and txz are odd; uz, sxx and szz are even.
        pieces = [
            0.5 * (direct[:, 0:1] - reflected[:, 0:1]),
            0.5 * (direct[:, 1:2] + reflected[:, 1:2]),
        ]
        if direct.shape[1] == 5:
            pieces.extend(
                [0.5 * (direct[:, 2:3] + reflected[:, 2:3]),
                 0.5 * (direct[:, 3:4] + reflected[:, 3:4]),
                 0.5 * (direct[:, 4:5] - reflected[:, 4:5])]
            )
        return torch.cat(pieces, dim=1)

    def _trace(self, coordinates_star: torch.Tensor) -> torch.Tensor:
        assert self.trace_network is not None
        x_local = 2.0 * coordinates_star[:, 0:1] / self.width_star
        dummy = torch.zeros_like(x_local)
        local = torch.cat([x_local, dummy], dim=1)
        direct = self.trace_network(local)
        reflected = self.trace_network(torch.cat([-x_local, dummy], dim=1))
        gx = 0.5 * (direct[:, 0:1] - reflected[:, 0:1])
        gz = 0.5 * (direct[:, 1:2] + reflected[:, 1:2])
        side = 1.0 - x_local.square()
        return torch.cat([gx * side, gz], dim=1)

    def _transform_displacement(
        self, raw_u: torch.Tensor, coordinates_star: torch.Tensor, layer_index: int
    ) -> torch.Tensor:
        x = coordinates_star[:, 0:1]
        z = coordinates_star[:, 1:2]
        side = 1.0 - torch.square(2.0 * x / self.width_star)
        if self.shared_trace:
            trace = self._trace(coordinates_star)
            if layer_index == 0:
                distance = self.interface_star - z
                return torch.cat(
                    [trace[:, 0:1] + distance * side * raw_u[:, 0:1],
                     trace[:, 1:2] + distance * raw_u[:, 1:2]], dim=1
                )
            fraction = (z - self.interface_star) / (self.depth_star - self.interface_star)
            bubble = fraction * (1.0 - fraction)
            return torch.cat(
                [(1.0-fraction)*trace[:, 0:1] + bubble*side*raw_u[:, 0:1],
                 (1.0-fraction)*trace[:, 1:2] + bubble*raw_u[:, 1:2]], dim=1
            )
        if not self.hard_boundaries:
            return raw_u
        if self.architecture == "global" or layer_index == 1:
            bottom = (self.depth_star - z) / (
                self.depth_star if self.architecture == "global" else self.depth_star - self.interface_star
            )
        else:
            bottom = torch.ones_like(z)
        return torch.cat([raw_u[:, 0:1] * side * bottom, raw_u[:, 1:2] * bottom], dim=1)

    def forward_layer(self, coordinates_star: torch.Tensor, layer_index: int) -> torch.Tensor:
        network_index = 0 if self.architecture == "global" else int(layer_index)
        local = self._input(coordinates_star, layer_index)
        raw = self._symmetric_output(self.networks[network_index], local)
        displacement = self._transform_displacement(raw[:, 0:2], coordinates_star, layer_index)
        return displacement if self.formulation == "displacement" else torch.cat([displacement, raw[:, 2:5]], dim=1)

    def transfer_compatible_state(self, other_state: dict[str, torch.Tensor]) -> None:
        current = self.state_dict()
        compatible = {key: value for key, value in other_state.items() if key in current and current[key].shape == value.shape}
        self.load_state_dict(compatible, strict=False)
