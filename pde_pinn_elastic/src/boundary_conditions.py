from __future__ import annotations

import math

import numpy as np
import torch


def cosine_pressure_numpy(x_m: np.ndarray, loading: dict) -> np.ndarray:
    x = np.asarray(x_m, dtype=float)
    center = float(loading.get("center_m", 0.0))
    half_width = float(loading["contact_half_width_m"])
    peak = float(loading["peak_pressure_kpa"]) * 1e3
    local = x - center
    inside = np.abs(local) <= half_width
    pressure = np.zeros_like(x)
    pressure[inside] = 0.5 * peak * (1.0 + np.cos(np.pi * local[inside] / half_width))
    return pressure


def cosine_pressure_torch(x_m: torch.Tensor, loading: dict) -> torch.Tensor:
    center = float(loading.get("center_m", 0.0))
    half_width = float(loading["contact_half_width_m"])
    peak = float(loading["peak_pressure_kpa"]) * 1e3
    local = x_m - center
    inside = torch.abs(local) <= half_width
    smooth = 0.5 * peak * (1.0 + torch.cos(math.pi * local / half_width))
    return torch.where(inside, smooth, torch.zeros_like(smooth))


def exact_cosine_load_n_per_m(loading: dict) -> float:
    """Integral of the compact cosine pressure over its 2a support."""
    return float(loading["peak_pressure_kpa"]) * 1e3 * float(loading["contact_half_width_m"])


def numerical_applied_load_n_per_m(loading: dict, *, points: int = 4001) -> float:
    center = float(loading.get("center_m", 0.0))
    half_width = float(loading["contact_half_width_m"])
    x = np.linspace(center - half_width, center + half_width, points)
    return float(np.trapz(cosine_pressure_numpy(x, loading), x))
