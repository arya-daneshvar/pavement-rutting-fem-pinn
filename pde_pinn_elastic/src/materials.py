from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import torch


@dataclass(frozen=True, slots=True)
class ElasticLayer:
    name: str
    top_m: float
    bottom_m: float
    E_pa: float
    nu: float

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("layer name must be non-empty")
        if not (0.0 <= self.top_m < self.bottom_m):
            raise ValueError(f"invalid depth interval for {self.name}")
        if not np.isfinite(self.E_pa) or self.E_pa <= 0.0:
            raise ValueError(f"E must be positive for {self.name}")
        if not np.isfinite(self.nu) or not (-1.0 < self.nu < 0.5):
            raise ValueError(f"plane-strain Poisson ratio must lie in (-1, 0.5) for {self.name}")

    @property
    def lame_pa(self) -> tuple[float, float]:
        mu = self.E_pa / (2.0 * (1.0 + self.nu))
        lam = self.E_pa * self.nu / ((1.0 + self.nu) * (1.0 - 2.0 * self.nu))
        return lam, mu


class LayerStack:
    """Deterministic, surface-to-bottom material assignment.

    Exact interfaces are assigned to the lower layer by convention. Strong-form
    PDE points are never placed there; interface constraints use paired one-sided
    points, so this convention never averages discontinuous coefficients.
    """

    def __init__(self, layers: Iterable[ElasticLayer], depth_m: float):
        self.layers = tuple(layers)
        self.depth_m = float(depth_m)
        if not self.layers:
            raise ValueError("at least one layer is required")
        tol = max(1e-12, self.depth_m * 1e-12)
        if abs(self.layers[0].top_m) > tol:
            raise ValueError("first layer must start at z=0")
        for above, below in zip(self.layers[:-1], self.layers[1:]):
            if abs(above.bottom_m - below.top_m) > tol:
                raise ValueError("layers must be contiguous and ordered")
        if abs(self.layers[-1].bottom_m - self.depth_m) > tol:
            raise ValueError("last layer must end at the domain bottom")

    @property
    def interfaces_m(self) -> np.ndarray:
        return np.asarray([layer.bottom_m for layer in self.layers[:-1]], dtype=float)

    def layer_index(self, z_m: np.ndarray | float) -> np.ndarray:
        z = np.asarray(z_m, dtype=float)
        tol = max(1e-12, self.depth_m * 1e-12)
        if np.any(z < -tol) or np.any(z > self.depth_m + tol):
            raise ValueError("depth lies outside the material stack")
        z = np.clip(z, 0.0, self.depth_m)
        return np.searchsorted(self.interfaces_m, z, side="right").astype(int)

    def properties_numpy(self, z_m: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
        idx = self.layer_index(z_m)
        E = np.asarray([layer.E_pa for layer in self.layers], dtype=float)[idx]
        nu = np.asarray([layer.nu for layer in self.layers], dtype=float)[idx]
        return E, nu

    def properties_torch(self, z_m: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        interfaces = torch.as_tensor(self.interfaces_m, dtype=z_m.dtype, device=z_m.device)
        idx = torch.bucketize(z_m.contiguous(), interfaces, right=True)
        E_values = torch.as_tensor(
            [layer.E_pa for layer in self.layers], dtype=z_m.dtype, device=z_m.device
        )
        nu_values = torch.as_tensor(
            [layer.nu for layer in self.layers], dtype=z_m.dtype, device=z_m.device
        )
        return E_values[idx], nu_values[idx]

    def one_sided_layers(self, interface_index: int) -> tuple[ElasticLayer, ElasticLayer]:
        if not 0 <= interface_index < len(self.layers) - 1:
            raise IndexError(interface_index)
        return self.layers[interface_index], self.layers[interface_index + 1]


def stack_from_config(config: dict) -> LayerStack:
    geometry = config["geometry"]
    materials = config["materials"]
    top = 0.0
    layers: list[ElasticLayer] = []
    for item in materials:
        thickness = float(item.get("thickness_m", geometry["depth_m"] - top))
        bottom = top + thickness
        layers.append(
            ElasticLayer(
                name=str(item["name"]),
                top_m=top,
                bottom_m=bottom,
                E_pa=float(item["E_mpa"]) * 1e6,
                nu=float(item["nu"]),
            )
        )
        top = bottom
    return LayerStack(layers, float(geometry["depth_m"]))
