from __future__ import annotations

import torch
from torch import nn


class MLP(nn.Module):
    def __init__(self, widths: list[int], activation: str = "tanh"):
        super().__init__()
        if len(widths) < 3 or widths[0] != 2 or widths[-1] != 2:
            raise ValueError("network widths must begin and end with 2 and include a hidden layer")
        activations = {"tanh": nn.Tanh, "silu": nn.SiLU}
        if activation not in activations:
            raise ValueError(f"unsupported activation: {activation}")
        blocks: list[nn.Module] = []
        for index, (left, right) in enumerate(zip(widths[:-1], widths[1:])):
            linear = nn.Linear(left, right)
            nn.init.xavier_normal_(linear.weight)
            nn.init.zeros_(linear.bias)
            blocks.append(linear)
            if index < len(widths) - 2:
                blocks.append(activations[activation]())
        self.layers = nn.Sequential(*blocks)

    def forward(self, coordinates_star: torch.Tensor) -> torch.Tensor:
        return self.layers(coordinates_star)


class ElasticPINN(nn.Module):
    """Global or layer-wise displacement network with a uniform calling API."""

    def __init__(
        self,
        n_layers: int,
        hidden_layers: int = 4,
        neurons: int = 48,
        activation: str = "tanh",
        architecture: str = "layerwise",
        enforce_load_symmetry: bool = False,
        hard_boundary_transform: bool = False,
        width_star: float = 1.0,
        depth_star: float = 1.0,
    ):
        super().__init__()
        widths = [2] + [int(neurons)] * int(hidden_layers) + [2]
        if architecture == "global":
            self.networks = nn.ModuleList([MLP(widths, activation)])
        elif architecture == "layerwise":
            self.networks = nn.ModuleList([MLP(widths, activation) for _ in range(n_layers)])
        else:
            raise ValueError("architecture must be 'global' or 'layerwise'")
        self.architecture = architecture
        self.n_material_layers = int(n_layers)
        self.enforce_load_symmetry = bool(enforce_load_symmetry)
        self.hard_boundary_transform = bool(hard_boundary_transform)
        self.width_star = float(width_star)
        self.depth_star = float(depth_star)

    def forward_layer(self, coordinates_star: torch.Tensor, layer_index: int) -> torch.Tensor:
        network_index = 0 if self.architecture == "global" else int(layer_index)
        network = self.networks[network_index]
        raw = network(coordinates_star)
        if self.enforce_load_symmetry:
            mirrored_coordinates = torch.cat(
                [-coordinates_star[:, 0:1], coordinates_star[:, 1:2]], dim=1
            )
            mirrored = network(mirrored_coordinates)
            raw = torch.cat(
                [0.5 * (raw[:, 0:1] - mirrored[:, 0:1]),
                 0.5 * (raw[:, 1:2] + mirrored[:, 1:2])],
                dim=1,
            )
        if self.hard_boundary_transform:
            x = coordinates_star[:, 0:1]
            z = coordinates_star[:, 1:2]
            bottom_factor = 1.0 - z / self.depth_star
            side_factor = 1.0 - torch.square(2.0 * x / self.width_star)
            raw = torch.cat(
                [raw[:, 0:1] * bottom_factor * side_factor,
                 raw[:, 1:2] * bottom_factor],
                dim=1,
            )
        return raw

    def forward(self, coordinates_star: torch.Tensor, layer_index: int = 0) -> torch.Tensor:
        return self.forward_layer(coordinates_star, layer_index)


def build_network(config: dict, n_layers: int) -> ElasticPINN:
    n = config["network"]
    length_m = float(config["nondimensionalization"]["length_m"])
    return ElasticPINN(
        n_layers=n_layers,
        hidden_layers=int(n["hidden_layers"]),
        neurons=int(n["neurons"]),
        activation=str(n.get("activation", "tanh")),
        architecture=str(n.get("architecture", "layerwise")),
        enforce_load_symmetry=bool(n.get("enforce_load_symmetry", False)),
        hard_boundary_transform=bool(n.get("hard_boundary_transform", False)),
        width_star=float(config["geometry"]["width_m"]) / length_m,
        depth_star=float(config["geometry"]["depth_m"]) / length_m,
    )
