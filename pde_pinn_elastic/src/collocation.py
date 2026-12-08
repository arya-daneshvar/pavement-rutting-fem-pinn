from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np
from scipy.stats import qmc

from .materials import LayerStack
from .nondimensional import Scales


@dataclass
class CollocationSet:
    interior: list[np.ndarray]
    loaded_surface: np.ndarray
    unloaded_surface: np.ndarray
    bottom: np.ndarray
    left: np.ndarray
    right: np.ndarray
    interfaces_minus: list[np.ndarray]
    interfaces_plus: list[np.ndarray]
    force_bottom: np.ndarray
    force_left: np.ndarray
    force_right: np.ndarray

    def arrays(self) -> dict[str, np.ndarray]:
        output: dict[str, np.ndarray] = {
            "loaded_surface": self.loaded_surface,
            "unloaded_surface": self.unloaded_surface,
            "bottom": self.bottom,
            "left": self.left,
            "right": self.right,
            "force_bottom": self.force_bottom,
            "force_left": self.force_left,
            "force_right": self.force_right,
        }
        for index, values in enumerate(self.interior):
            output[f"interior_{index}"] = values
        for index, values in enumerate(self.interfaces_minus):
            output[f"interface_{index}_minus"] = values
            output[f"interface_{index}_plus"] = self.interfaces_plus[index]
        return output

    def save(self, path: str | Path, seed: int) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, seed=np.asarray(seed, dtype=np.int64), **self.arrays())


def _sobol(n: int, dimensions: int, seed: int) -> np.ndarray:
    if n <= 0:
        return np.empty((0, dimensions), dtype=float)
    sampler = qmc.Sobol(d=dimensions, scramble=True, seed=int(seed))
    # Generate a balanced power-of-two net, then take the requested prefix.
    return sampler.random_base2(int(math.ceil(math.log2(n))))[:n]


def _segment_points(start: float, end: float, n: int, seed: int) -> np.ndarray:
    if n <= 0 or end <= start:
        return np.empty((0,), dtype=float)
    return start + (end - start) * _sobol(n, 1, seed)[:, 0]


def generate_collocation(
    config: dict,
    stack: LayerStack,
    scales: Scales,
    *,
    seed: int,
    validation: bool = False,
) -> CollocationSet:
    counts = config["collocation"]["validation" if validation else "train"]
    width = float(config["geometry"]["width_m"])
    depth = float(config["geometry"]["depth_m"])
    xmin, xmax = -0.5 * width, 0.5 * width
    loading = config["loading"]
    center = float(loading.get("center_m", 0.0))
    half = float(loading["contact_half_width_m"])
    edge_bias_fraction = float(config["collocation"].get("focused_fraction", 0.35))
    interface_epsilon = float(config["interfaces"]["epsilon_m"])
    interior: list[np.ndarray] = []
    n_interior = int(counts["interior_per_layer"])
    for index, layer in enumerate(stack.layers):
        n_focus = int(round(n_interior * edge_bias_fraction))
        n_uniform = n_interior - n_focus
        uv = _sobol(n_uniform, 2, seed + 100 * index + 1)
        x = xmin + width * uv[:, 0]
        margin = min(interface_epsilon, 0.1 * (layer.bottom_m - layer.top_m))
        z = layer.top_m + margin + (layer.bottom_m - layer.top_m - 2 * margin) * uv[:, 1]
        uniform = np.column_stack([x, z])
        focus_uv = _sobol(n_focus, 2, seed + 100 * index + 2)
        focus_width = min(width, 6.0 * half)
        x_focus = center - 0.5 * focus_width + focus_width * focus_uv[:, 0]
        # Half the focused depths cluster near the top of each layer; a
        # quadratic map increases density near its upper interface.
        z_focus = layer.top_m + margin + (
            layer.bottom_m - layer.top_m - 2 * margin
        ) * np.square(focus_uv[:, 1])
        interior.append(np.vstack([uniform, np.column_stack([x_focus, z_focus])]) / scales.length_m)

    n_surface = int(counts["surface"])
    x_loaded = _segment_points(center - half, center + half, n_surface, seed + 501)
    loaded = np.column_stack([x_loaded, np.zeros_like(x_loaded)]) / scales.length_m
    left_span = max(center - half - xmin, 0.0)
    right_span = max(xmax - center - half, 0.0)
    total_span = left_span + right_span
    n_left = int(round(n_surface * left_span / total_span)) if total_span else 0
    x_unloaded = np.concatenate(
        [
            _segment_points(xmin, center - half, n_left, seed + 502),
            _segment_points(center + half, xmax, n_surface - n_left, seed + 503),
        ]
    )
    unloaded = np.column_stack([x_unloaded, np.zeros_like(x_unloaded)]) / scales.length_m

    n_boundary = int(counts["boundary"])
    xb = _segment_points(xmin, xmax, n_boundary, seed + 504)
    bottom = np.column_stack([xb, np.full_like(xb, depth)]) / scales.length_m
    zl = _segment_points(0.0, depth, n_boundary, seed + 505)
    zr = _segment_points(0.0, depth, n_boundary, seed + 506)
    left = np.column_stack([np.full_like(zl, xmin), zl]) / scales.length_m
    right = np.column_stack([np.full_like(zr, xmax), zr]) / scales.length_m

    n_interface = int(counts["interface"])
    interfaces_minus: list[np.ndarray] = []
    interfaces_plus: list[np.ndarray] = []
    for index, zi in enumerate(stack.interfaces_m):
        xi = _segment_points(xmin, xmax, n_interface, seed + 600 + index)
        interfaces_minus.append(
            np.column_stack([xi, np.full_like(xi, zi - interface_epsilon)]) / scales.length_m
        )
        interfaces_plus.append(
            np.column_stack([xi, np.full_like(xi, zi + interface_epsilon)]) / scales.length_m
        )

    n_force = int(counts.get("force", max(33, n_boundary)))
    # Fixed ordered Gauss-like integration grids are required by trapz.
    xf = np.linspace(xmin, xmax, n_force)
    zf = np.linspace(0.0, depth, n_force)
    force_bottom = np.column_stack([xf, np.full_like(xf, depth)]) / scales.length_m
    force_left = np.column_stack([np.full_like(zf, xmin), zf]) / scales.length_m
    force_right = np.column_stack([np.full_like(zf, xmax), zf]) / scales.length_m
    return CollocationSet(
        interior, loaded, unloaded, bottom, left, right,
        interfaces_minus, interfaces_plus, force_bottom, force_left, force_right,
    )
