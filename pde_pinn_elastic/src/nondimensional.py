from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True, slots=True)
class Scales:
    """Consistent scales for strong-form linear elasticity.

    Uc = sigma_c * Lc / E_ref makes sigma/sigma_c equal to the
    dimensionless constitutive response based on E/E_ref and grad*(u*).
    """

    length_m: float
    stress_pa: float
    modulus_pa: float
    displacement_m: float

    @classmethod
    def create(cls, length_m: float, stress_pa: float, modulus_pa: float) -> "Scales":
        values = np.asarray([length_m, stress_pa, modulus_pa], dtype=float)
        if not np.isfinite(values).all() or np.any(values <= 0):
            raise ValueError("all characteristic scales must be finite and positive")
        return cls(
            length_m=float(length_m),
            stress_pa=float(stress_pa),
            modulus_pa=float(modulus_pa),
            displacement_m=float(stress_pa * length_m / modulus_pa),
        )

    @classmethod
    def from_config(cls, config: dict) -> "Scales":
        n = config["nondimensionalization"]
        return cls.create(
            length_m=float(n["length_m"]),
            stress_pa=float(n["stress_kpa"]) * 1e3,
            modulus_pa=float(n["modulus_mpa"]) * 1e6,
        )

    def coordinates_star(self, coordinates_m):
        return coordinates_m / self.length_m

    def coordinates_m(self, coordinates_star):
        return coordinates_star * self.length_m

    def displacement_star(self, displacement_m):
        return displacement_m / self.displacement_m

    def displacement_dimensional(self, displacement_star):
        return displacement_star * self.displacement_m

    def stress_star(self, stress_pa):
        return stress_pa / self.stress_pa

    def stress_dimensional(self, stress_star):
        return stress_star * self.stress_pa

    def strain_dimensional(self, strain_star):
        return strain_star * (self.displacement_m / self.length_m)

    @property
    def equilibrium_scale_pa_per_m(self) -> float:
        return self.stress_pa / self.length_m

    @property
    def force_scale_n_per_m(self) -> float:
        return self.stress_pa * self.length_m


def as_tensor(array, *, dtype: torch.dtype, device: torch.device | str) -> torch.Tensor:
    return torch.as_tensor(array, dtype=dtype, device=device)
