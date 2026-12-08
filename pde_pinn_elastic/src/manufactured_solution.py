from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .autodiff_mechanics import displacement_strain_stress, equilibrium_residual
from .materials import ElasticLayer
from .network import ElasticPINN
from .nondimensional import Scales


COEFFICIENTS = (0.08, -0.03, 0.05, 0.02)  # A, B, C, D


def exact_displacement_star(coordinates_star: torch.Tensor) -> torch.Tensor:
    x = coordinates_star[:, 0:1]
    z = coordinates_star[:, 1:2]
    A, B, C, D = COEFFICIENTS
    ux = A * x.square() * z + B * z.square()
    uz = C * x * z.square() + D * x.square()
    return torch.cat([ux, uz], dim=1)


class ExactManufacturedModel(torch.nn.Module):
    def forward_layer(self, coordinates_star: torch.Tensor, layer_index: int = 0) -> torch.Tensor:
        return exact_displacement_star(coordinates_star)


def body_force_star(coordinates_star: torch.Tensor, layer: ElasticLayer, scales: Scales) -> torch.Tensor:
    x = coordinates_star[:, 0:1]
    z = coordinates_star[:, 1:2]
    A, B, C, D = COEFFICIENTS
    E_hat = layer.E_pa / scales.modulus_pa
    mu = E_hat / (2.0 * (1.0 + layer.nu))
    lam = E_hat * layer.nu / ((1.0 + layer.nu) * (1.0 - 2.0 * layer.nu))
    rx = 2.0 * mu * B + (4.0 * mu * A + 2.0 * lam * (A + C) + 2.0 * mu * C) * z
    rz = 2.0 * mu * D + (2.0 * mu * A + 4.0 * mu * C + 2.0 * lam * (A + C)) * x
    return -torch.cat([rx, rz], dim=1)


def analytic_strain_star(coordinates_star: torch.Tensor) -> torch.Tensor:
    x = coordinates_star[:, 0:1]
    z = coordinates_star[:, 1:2]
    A, B, C, D = COEFFICIENTS
    return torch.cat(
        [2.0 * A * x * z, 2.0 * C * x * z, A * x.square() + 2.0 * B * z + C * z.square() + 2.0 * D * x],
        dim=1,
    )


def mechanics_identity_check(dtype: torch.dtype = torch.float64) -> dict[str, float]:
    scales = Scales.create(1.0, 1e6, 200e6)
    layer = ElasticLayer("manufactured", 0.0, 1.0, 200e6, 0.27)
    points = torch.tensor(
        [[-0.73, 0.12], [-0.25, 0.67], [0.41, 0.38], [0.88, 0.91]],
        dtype=dtype,
        requires_grad=True,
    )
    fields = displacement_strain_stress(ExactManufacturedModel(), points, layer, scales)
    residual = equilibrium_residual(fields, body_force_star(points, layer, scales))
    return {
        "strain_max_abs_error": float(torch.max(torch.abs(fields.strain_star - analytic_strain_star(points))).detach()),
        "equilibrium_max_abs_error": float(torch.max(torch.abs(residual)).detach()),
    }


def _sample_interior(n: int, seed: int, dtype: torch.dtype) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    values = np.column_stack([rng.uniform(-1.0, 1.0, n), rng.uniform(0.0, 1.0, n)])
    return torch.tensor(values, dtype=dtype, requires_grad=True)


def _sample_boundary(n_each: int, seed: int, dtype: torch.dtype) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    a = rng.uniform(0.0, 1.0, n_each)
    b = rng.uniform(-1.0, 1.0, n_each)
    values = np.vstack(
        [np.column_stack([np.full(n_each, -1.0), a]), np.column_stack([np.full(n_each, 1.0), a]),
         np.column_stack([b, np.zeros(n_each)]), np.column_stack([b, np.ones(n_each)])]
    )
    return torch.tensor(values, dtype=dtype, requires_grad=True)


def run_manufactured_training(output_dir: str | Path, *, seed: int = 3103, epochs: int = 800) -> dict:
    """Train without interior displacement labels; only PDE/body-force and exact boundary data are used."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    dtype = torch.float64
    torch.set_default_dtype(dtype)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    scales = Scales.create(1.0, 1e6, 200e6)
    layer = ElasticLayer("manufactured", 0.0, 1.0, 200e6, 0.27)
    model = ElasticPINN(1, hidden_layers=4, neurons=48, architecture="global").to(dtype=dtype)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    validation = _sample_interior(1024, seed + 1, dtype)
    boundary_validation = _sample_boundary(128, seed + 2, dtype)
    history = []
    start = time.perf_counter()
    best = float("inf")
    best_state = None
    for epoch in range(1, epochs + 1):
        interior = _sample_interior(256, seed + 1000 + epoch, dtype)
        boundary = _sample_boundary(64, seed + 2000 + epoch, dtype)
        fields = displacement_strain_stress(model, interior, layer, scales)
        eq = equilibrium_residual(fields, body_force_star(interior, layer, scales))
        boundary_error = model.forward_layer(boundary, 0) - exact_displacement_star(boundary)
        eq_loss = torch.mean(eq.square())
        bc_loss = torch.mean(boundary_error.square())
        total = eq_loss + 20.0 * bc_loss
        optimizer.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 100.0)
        optimizer.step()
        if epoch == 1 or epoch % 25 == 0 or epoch == epochs:
            vf = displacement_strain_stress(model, validation, layer, scales)
            vr = equilibrium_residual(vf, body_force_star(validation, layer, scales))
            vu = model.forward_layer(validation, 0)
            exact = exact_displacement_star(validation)
            vb = model.forward_layer(boundary_validation, 0) - exact_displacement_star(boundary_validation)
            val_eq = float(torch.sqrt(torch.mean(vr.square())).detach())
            val_u_rmse = float(torch.sqrt(torch.mean((vu - exact).square())).detach())
            val_bc = float(torch.sqrt(torch.mean(vb.square())).detach())
            score = val_eq + val_u_rmse
            history.append({"epoch": epoch, "train_total": float(total.detach()), "validation_eq_rmse_star": val_eq,
                            "validation_u_rmse_star": val_u_rmse, "validation_bc_rmse_star": val_bc})
            if score < best:
                best = score
                best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    vf = displacement_strain_stress(model, validation, layer, scales)
    vr = equilibrium_residual(vf, body_force_star(validation, layer, scales))
    predicted = model.forward_layer(validation, 0)
    exact = exact_displacement_star(validation)
    amplitude = float(torch.sqrt(torch.mean(exact.square())).detach())
    metrics = {
        **mechanics_identity_check(dtype),
        "validation_equilibrium_rmse_star": float(torch.sqrt(torch.mean(vr.square())).detach()),
        "validation_equilibrium_max_star": float(torch.max(torch.abs(vr)).detach()),
        "validation_displacement_rmse_star": float(torch.sqrt(torch.mean((predicted - exact).square())).detach()),
        "validation_displacement_nrmse": float(torch.sqrt(torch.mean((predicted - exact).square())).detach()) / max(amplitude, 1e-15),
        "epochs": epochs,
        "training_seconds": time.perf_counter() - start,
        "uses_interior_displacement_labels": False,
        "pass": False,
    }
    metrics["pass"] = bool(
        metrics["strain_max_abs_error"] < 1e-12
        and metrics["equilibrium_max_abs_error"] < 1e-11
        and metrics["validation_equilibrium_rmse_star"] < 2e-2
        and metrics["validation_displacement_nrmse"] < 5e-2
    )
    torch.save({"model_state": model.state_dict(), "seed": seed, "metrics": metrics}, output / "checkpoint.pt")
    pd.DataFrame(history).to_csv(output / "convergence.csv", index=False)
    np.savez_compressed(output / "validation_points.npz", coordinates_star=validation.detach().numpy())
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics
