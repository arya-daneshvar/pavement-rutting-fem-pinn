"""Independent post-training Q4 FEM benchmark for the elastic PINN.

Nothing in this module is imported by ``train.py``. FEM fields are generated
only after PINN optimization and are never included in a training loss.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

from .boundary_conditions import cosine_pressure_numpy
from .materials import LayerStack


def plane_strain_matrix(E_pa: float, nu: float) -> np.ndarray:
    factor = E_pa / ((1.0 + nu) * (1.0 - 2.0 * nu))
    return factor * np.asarray(
        [[1.0 - nu, nu, 0.0], [nu, 1.0 - nu, 0.0], [0.0, 0.0, 0.5 * (1.0 - 2.0 * nu)]],
        dtype=float,
    )


def q4_B(coordinates: np.ndarray, xi: float, eta: float) -> tuple[np.ndarray, float, np.ndarray]:
    dnat = 0.25 * np.asarray(
        [[-(1-eta), -(1-xi)], [1-eta, -(1+xi)], [1+eta, 1+xi], [-(1+eta), 1-xi]],
        dtype=float,
    )
    jacobian = dnat.T @ coordinates
    determinant = float(np.linalg.det(jacobian))
    if determinant <= 0:
        raise ValueError("non-positive Q4 Jacobian")
    derivatives = dnat @ np.linalg.inv(jacobian)
    B = np.zeros((3, 8), dtype=float)
    for node, (dx, dz) in enumerate(derivatives):
        B[0, 2 * node] = dx
        B[1, 2 * node + 1] = dz
        B[2, 2 * node] = dz
        B[2, 2 * node + 1] = dx
    shape = 0.25 * np.asarray(
        [(1-xi)*(1-eta), (1+xi)*(1-eta), (1+xi)*(1+eta), (1-xi)*(1+eta)]
    )
    return B, determinant, shape


@dataclass
class FEMSolution:
    x_m: np.ndarray
    z_m: np.ndarray
    nodes_m: np.ndarray
    elements: np.ndarray
    element_layers: np.ndarray
    displacement_m: np.ndarray
    applied_load_n_per_m: float
    reaction_n_per_m: float
    free_residual_relative: float


def _grid(config: dict, stack: LayerStack, refinement: int = 1) -> tuple[np.ndarray, np.ndarray]:
    fem = config.get("fem", {})
    width = float(config["geometry"]["width_m"])
    nx = int(fem.get("nx", 120)) * refinement
    x = np.linspace(-0.5 * width, 0.5 * width, nx + 1)
    z_parts = []
    per_layer = fem.get("elements_per_layer", [10] * len(stack.layers))
    if len(per_layer) != len(stack.layers):
        raise ValueError("fem.elements_per_layer must match the number of layers")
    for index, (layer, count) in enumerate(zip(stack.layers, per_layer)):
        part = np.linspace(layer.top_m, layer.bottom_m, int(count) * refinement + 1)
        z_parts.append(part if index == 0 else part[1:])
    return x, np.concatenate(z_parts)


def solve(config: dict, stack: LayerStack, *, refinement: int = 1) -> FEMSolution:
    x, z = _grid(config, stack, refinement)
    nx, nz = len(x) - 1, len(z) - 1
    xx, zz = np.meshgrid(x, z)
    nodes = np.column_stack([xx.ravel(), zz.ravel()])
    elements = []
    layers = []
    for iz in range(nz):
        for ix in range(nx):
            n0 = iz * (nx + 1) + ix
            elements.append([n0, n0 + 1, n0 + nx + 2, n0 + nx + 1])
            layers.append(int(stack.layer_index(0.5 * (z[iz] + z[iz + 1]))))
    elements = np.asarray(elements, dtype=int)
    layers = np.asarray(layers, dtype=int)
    ndof = 2 * len(nodes)
    rows, columns, values = [], [], []
    gauss = (-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0))
    for element_index, connectivity in enumerate(elements):
        C = plane_strain_matrix(stack.layers[layers[element_index]].E_pa, stack.layers[layers[element_index]].nu)
        coordinates = nodes[connectivity]
        stiffness = np.zeros((8, 8), dtype=float)
        for xi in gauss:
            for eta in gauss:
                B, detj, _ = q4_B(coordinates, xi, eta)
                stiffness += B.T @ C @ B * detj
        dofs = np.column_stack([2 * connectivity, 2 * connectivity + 1]).ravel()
        rr, cc = np.meshgrid(dofs, dofs, indexing="ij")
        rows.extend(rr.ravel()); columns.extend(cc.ravel()); values.extend(stiffness.ravel())
    K = coo_matrix((values, (rows, columns)), shape=(ndof, ndof)).tocsr()
    rhs = np.zeros(ndof, dtype=float)
    top_nodes = np.arange(nx + 1)
    for first, second in zip(top_nodes[:-1], top_nodes[1:]):
        xa, xb = nodes[[first, second], 0]
        length = xb - xa
        for xi_line in gauss:
            n1, n2 = 0.5 * (1.0 - xi_line), 0.5 * (1.0 + xi_line)
            xq = n1 * xa + n2 * xb
            pressure = float(cosine_pressure_numpy(np.asarray([xq]), config["loading"])[0])
            rhs[2 * first + 1] += n1 * pressure * length / 2.0
            rhs[2 * second + 1] += n2 * pressure * length / 2.0
    bottom_nodes = np.arange(nz * (nx + 1), (nz + 1) * (nx + 1))
    left_nodes = np.arange(0, len(nodes), nx + 1)
    right_nodes = left_nodes + nx
    fixed = np.unique(np.concatenate([2*bottom_nodes, 2*bottom_nodes+1, 2*left_nodes, 2*right_nodes]))
    free = np.setdiff1d(np.arange(ndof), fixed)
    displacement = np.zeros(ndof, dtype=float)
    displacement[free] = spsolve(K[free][:, free], rhs[free])
    residual = K @ displacement - rhs
    applied = float(np.sum(rhs[1::2]))
    reaction = float(np.sum(residual[fixed[fixed % 2 == 1]]))
    relative = float(np.linalg.norm(residual[free]) / max(np.linalg.norm(rhs[free]), 1.0))
    if not np.isfinite(displacement).all() or relative > 1e-8:
        raise RuntimeError(f"FEM solution failed equilibrium check: {relative:.3e}")
    return FEMSolution(x, z, nodes, elements, layers, displacement.reshape(-1, 2), applied, reaction, relative)


def evaluate_points(solution: FEMSolution, stack: LayerStack, points_m: np.ndarray) -> dict[str, np.ndarray]:
    points = np.asarray(points_m, dtype=float)
    nx = len(solution.x_m) - 1
    ix = np.clip(np.searchsorted(solution.x_m, points[:, 0], side="right") - 1, 0, nx - 1)
    iz = np.clip(np.searchsorted(solution.z_m, points[:, 1], side="right") - 1, 0, len(solution.z_m) - 2)
    displacement = np.zeros((len(points), 2), dtype=float)
    strain = np.zeros((len(points), 3), dtype=float)
    stress = np.zeros((len(points), 3), dtype=float)
    for row, (px, pz, i, j) in enumerate(zip(points[:, 0], points[:, 1], ix, iz)):
        element_index = int(j * nx + i)
        connectivity = solution.elements[element_index]
        x0, x1 = solution.x_m[i], solution.x_m[i + 1]
        z0, z1 = solution.z_m[j], solution.z_m[j + 1]
        xi = 2.0 * (px - x0) / (x1 - x0) - 1.0
        eta = 2.0 * (pz - z0) / (z1 - z0) - 1.0
        B, _, shape = q4_B(solution.nodes_m[connectivity], xi, eta)
        ue = solution.displacement_m[connectivity].ravel()
        displacement[row] = shape @ solution.displacement_m[connectivity]
        strain[row] = B @ ue
        layer_index = int(stack.layer_index(pz))
        layer = stack.layers[layer_index]
        stress[row] = plane_strain_matrix(layer.E_pa, layer.nu) @ strain[row]
    return {"displacement_m": displacement, "strain": strain, "stress_pa": stress}


def save_solution(solution: FEMSolution, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path, x_m=solution.x_m, z_m=solution.z_m, nodes_m=solution.nodes_m,
        elements=solution.elements, element_layers=solution.element_layers,
        displacement_m=solution.displacement_m,
        applied_load_n_per_m=solution.applied_load_n_per_m,
        reaction_n_per_m=solution.reaction_n_per_m,
        free_residual_relative=solution.free_residual_relative,
    )
