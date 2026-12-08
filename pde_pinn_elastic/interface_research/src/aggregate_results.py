"""Aggregate the controlled interface-research experiments.

This module is deliberately post-processing only.  It reads immutable run
artifacts and the independent FEM evaluations produced after training; it is
never imported by the PINN training path.
"""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
CONTRAST_ROOT = ROOT / "results" / "contrast"
MATRIX_ROOT = ROOT / "results" / "matrix"
FIGURE_ROOT = ROOT / "figures"
CHECKPOINT_ROOT = ROOT / "checkpoints"

GATES = {
    "uz_nrmse": 0.10,
    "szz_nrmse": 0.15,
    "force_imbalance": 0.05,
    "interface_u_rmse": 0.01,
    "interface_szz_rmse": 0.03,
    "interface_txz_rmse": 0.03,
    # Predeclared audit guards for the requested "no concealed local failure"
    # gate.  They supplement rather than replace the required RMSE limits.
    "interface_u_max": 0.03,
    "interface_traction_max": 0.10,
}


def read_json(path: Path) -> dict[str, Any]:
    with path.open() as handle:
        return json.load(handle)


def read_yaml(path: Path) -> dict[str, Any]:
    with path.open() as handle:
        return yaml.safe_load(handle)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"No rows supplied for {path}")
    columns: list[str] = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def interface_value(data: dict[str, Any], component: str, statistic: str = "rmse_star") -> float:
    return float(data["interface_exact"][f"interface_{component}_metrics"][statistic])


def screening(data: dict[str, Any]) -> tuple[bool, str]:
    checks = {
        "uz": data["benchmark_combined"]["uz"]["nrmse"] <= GATES["uz_nrmse"],
        "szz": data["benchmark_combined"]["szz"]["nrmse"] <= GATES["szz_nrmse"],
        "force": data["force"]["vertical_imbalance_fraction"] <= GATES["force_imbalance"],
        "ux_jump": interface_value(data, "ux") <= GATES["interface_u_rmse"],
        "uz_jump": interface_value(data, "uz") <= GATES["interface_u_rmse"],
        "szz_jump": interface_value(data, "szz") <= GATES["interface_szz_rmse"],
        "txz_jump": interface_value(data, "txz") <= GATES["interface_txz_rmse"],
        "local_u": max(interface_value(data, "ux", "max_star"), interface_value(data, "uz", "max_star"))
        <= GATES["interface_u_max"],
        "local_t": max(interface_value(data, "szz", "max_star"), interface_value(data, "txz", "max_star"))
        <= GATES["interface_traction_max"],
        "no_fem_supervision": not bool(data["uses_fem_fields_in_training"]),
    }
    failed = [key for key, passed in checks.items() if not passed]
    return not failed, "pass" if not failed else "fail: " + ";".join(failed)


def common_row(label: str, data: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    run = data["run"]
    passed, status = screening(data)
    return {
        "experiment": label,
        "seed": run["seed"],
        "architecture": run["architecture"],
        "formulation": run["formulation"],
        "interface_strategy": run["interface_strategy"],
        "hard_boundaries": config.get("model", {}).get("hard_boundaries", "n/a"),
        "shared_trace": config.get("model", {}).get("shared_trace", False),
        "material_ratio": run["material_ratio"],
        "epochs": run["epochs_completed"],
        "optimizer": "Adam (fresh state at each curriculum stage)",
        "final_stage_weights": json.dumps(config.get("training", {}).get("stages", [{}])[-1].get("weights", {}), sort_keys=True),
        "train_interior_per_layer": config.get("collocation", {}).get("train", {}).get("interior_per_layer", "n/a"),
        "train_interface": config.get("collocation", {}).get("train", {}).get("interface", "n/a"),
        "uz_nrmse": data["benchmark_combined"]["uz"]["nrmse"],
        "szz_nrmse": data["benchmark_combined"]["szz"]["nrmse"],
        "sxx_nrmse": data["benchmark_combined"]["sxx"]["nrmse"],
        "txz_nrmse": data["benchmark_combined"]["txz"]["nrmse"],
        "force_imbalance_fraction": data["force"]["vertical_imbalance_fraction"],
        "interface_ux_rmse": interface_value(data, "ux"),
        "interface_uz_rmse": interface_value(data, "uz"),
        "interface_szz_rmse": interface_value(data, "szz"),
        "interface_txz_rmse": interface_value(data, "txz"),
        "upper_pde_rmse": data["pde_by_layer"]["0"]["combined_rmse"],
        "lower_pde_rmse": data["pde_by_layer"]["1"]["combined_rmse"],
        "runtime_s": run["wall_seconds"],
        "peak_rss_delta_mb": run["peak_rss_delta_mb"],
        "fem_supervision": bool(data["uses_fem_fields_in_training"]),
        "screening_pass": passed,
        "screening_status": status,
    }


def baseline_row() -> dict[str, Any]:
    base = ROOT / "frozen_baseline" / "refined_seed_3103"
    metrics = read_json(base / "metrics.json")
    manifest = read_json(base / "run_manifest.json")
    config = read_yaml(ROOT / "frozen_baseline" / "two_layer_smoke.yaml")
    fields = metrics["benchmark_fields"]
    interface = metrics["interfaces"][0]
    return {
        "experiment": "frozen_prior_layerwise_global_normalization",
        "seed": manifest["seed"],
        "architecture": manifest["architecture"],
        "formulation": "displacement",
        "interface_strategy": "fixed_paired_offset",
        "hard_boundaries": True,
        "shared_trace": False,
        "material_ratio": 50.0,
        "epochs": sum(stage["epochs"] for stage in config["training"]["stages"]),
        "optimizer": "Adam + L-BFGS",
        "final_stage_weights": json.dumps(config["training"]["stages"][-1]["weights"], sort_keys=True),
        "train_interior_per_layer": config["collocation"]["train"]["interior_per_layer"],
        "train_interface": config["collocation"]["train"]["interface"],
        "uz_nrmse": fields["uz_m"]["nrmse"],
        "szz_nrmse": fields["szz_pa"]["nrmse"],
        "sxx_nrmse": fields["sxx_pa"]["nrmse"],
        "txz_nrmse": fields["txz_pa"]["nrmse"],
        "force_imbalance_fraction": metrics["pde"]["validation_losses"]["force_imbalance_fraction"],
        "interface_ux_rmse": interface["interface_ux_rmse_star"],
        "interface_uz_rmse": interface["interface_uz_rmse_star"],
        "interface_szz_rmse": interface["interface_szz_rmse_star"],
        "interface_txz_rmse": interface["interface_txz_rmse_star"],
        "upper_pde_rmse": "not separated in frozen evaluator",
        "lower_pde_rmse": "not separated in frozen evaluator",
        "runtime_s": manifest["wall_seconds"],
        "peak_rss_delta_mb": manifest["peak_rss_delta_mb"],
        "fem_supervision": False,
        "screening_pass": False,
        "screening_status": "fail: uz;szz;force;szz_jump;local_t",
    }


def collect_runs(root: Path, names: list[str]) -> list[tuple[str, Path, dict[str, Any], dict[str, Any]]]:
    result = []
    for name in names:
        path = root / name
        result.append((name, path, read_json(path / "evaluation_metrics.json"), read_yaml(path / "effective_config.yaml")))
    return result


def aggregate() -> None:
    FIGURE_ROOT.mkdir(exist_ok=True)
    CHECKPOINT_ROOT.mkdir(exist_ok=True)

    contrast_names = [
        "global_ratio_1",
        "global_ratio_2",
        "global_ratio_5",
        "global_ratio_10",
        "global_ratio_20",
        "global_ratio_50",
        "global_ratio_50_direct",
    ]
    matrix_names = [
        "dd_displacement_fixed",
        "dd_displacement_al",
        "dd_mixed_fixed",
        "dd_mixed_al",
        "dd_mixed_al_gradient_balanced",
        "dd_displacement_shared_trace",
        "dd_mixed_al_soft_boundaries",
    ]
    contrast = collect_runs(CONTRAST_ROOT, contrast_names)
    matrix = collect_runs(MATRIX_ROOT, matrix_names)

    contrast_rows = [common_row(name, data, config) for name, _, data, config in contrast]
    matrix_rows = [baseline_row(), *[common_row(name, data, config) for name, _, data, config in matrix]]
    write_csv(ROOT / "contrast_sweep_metrics.csv", contrast_rows)
    write_csv(ROOT / "experiment_matrix.csv", matrix_rows)

    interface_rows: list[dict[str, Any]] = []
    force_rows: list[dict[str, Any]] = []
    benchmark_rows: list[dict[str, Any]] = []
    all_runs = [(f"contrast/{n}", p, d, c) for n, p, d, c in contrast] + [
        (f"matrix/{n}", p, d, c) for n, p, d, c in matrix
    ]
    for label, _, data, _ in all_runs:
        for method in ("interface_exact", "interface_paired"):
            for component in ("ux", "uz", "szz", "txz"):
                values = data[method][f"interface_{component}_metrics"]
                interface_rows.append(
                    {
                        "experiment": label,
                        "evaluation": method.removeprefix("interface_"),
                        "component": component,
                        **values,
                    }
                )
        force_rows.append({"experiment": label, **data["force"]})
        for layer, fields in [("combined", data["benchmark_combined"]), *data["benchmark_by_layer"].items()]:
            for field, values in fields.items():
                benchmark_rows.append({"experiment": label, "layer": layer, "field": field, **values})
    write_csv(ROOT / "interface_metrics.csv", interface_rows)
    write_csv(ROOT / "force_balance_metrics.csv", force_rows)
    write_csv(ROOT / "benchmark_metrics.csv", benchmark_rows)

    gradient_rows: list[dict[str, Any]] = []
    for label, path, _, _ in all_runs:
        with (path / "gradient_diagnostics.csv").open() as handle:
            for row in csv.DictReader(handle):
                gradient_rows.append({"experiment": label, **row})
    write_csv(ROOT / "gradient_diagnostics.csv", gradient_rows)

    seed_rows = []
    for row in matrix_rows:
        seed_rows.append(
            {
                "experiment": row["experiment"],
                "screening_seed": row["seed"],
                "screening_pass": row["screening_pass"],
                "repeat_seeds_run": 0,
                "three_seed_stability": "not evaluated",
                "reason": "No target-contrast screening candidate passed every required field, force, and interface gate.",
            }
        )
    write_csv(ROOT / "seed_stability.csv", seed_rows)

    # Preserve the exact selected model states in a small central index.
    for name, path, _, _ in matrix:
        shutil.copy2(path / "best_model.pt", CHECKPOINT_ROOT / f"{name}_seed4103.pt")
    shutil.copy2(CONTRAST_ROOT / "global_ratio_50" / "best_model.pt", CHECKPOINT_ROOT / "global_ratio_50_continuation_seed6103.pt")
    shutil.copy2(CONTRAST_ROOT / "global_ratio_50_direct" / "best_model.pt", CHECKPOINT_ROOT / "global_ratio_50_direct_seed6103.pt")

    make_figures(contrast_rows, matrix_rows)
    make_hash_manifest()


def make_figures(contrast_rows: list[dict[str, Any]], matrix_rows: list[dict[str, Any]]) -> None:
    continuation = [row for row in contrast_rows if not row["experiment"].endswith("direct")]
    ratios = np.array([float(row["material_ratio"]) for row in continuation])
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    specs = [
        ("uz_nrmse", GATES["uz_nrmse"], r"$u_z$ NRMSE"),
        ("szz_nrmse", GATES["szz_nrmse"], r"$\sigma_{zz}$ NRMSE"),
        ("force_imbalance_fraction", GATES["force_imbalance"], "vertical force imbalance"),
        ("interface_szz_rmse", GATES["interface_szz_rmse"], r"interface $J_n$ RMSE"),
    ]
    for axis, (key, limit, title) in zip(axes.flat, specs):
        axis.plot(ratios, [float(row[key]) for row in continuation], "o-", label="continuation")
        direct = contrast_rows[-1]
        axis.scatter([50], [float(direct[key])], marker="x", s=70, label="ratio 50 direct")
        axis.axhline(limit, color="black", linestyle="--", linewidth=1, label="gate")
        axis.set_xscale("log")
        axis.set_xlabel(r"$E_\mathrm{upper}/E_\mathrm{lower}$")
        axis.set_ylabel(title)
        axis.grid(alpha=0.25)
    axes[0, 0].legend(fontsize=8)
    fig.savefig(FIGURE_ROOT / "contrast_sweep.png", dpi=180)
    plt.close(fig)

    labels = [str(row["experiment"]).replace("dd_", "") for row in matrix_rows]
    y = np.arange(len(labels))
    fig, axes = plt.subplots(1, 3, figsize=(14, 6), constrained_layout=True)
    for axis, key, gate, title in [
        (axes[0], "uz_nrmse", GATES["uz_nrmse"], r"$u_z$ NRMSE"),
        (axes[1], "szz_nrmse", GATES["szz_nrmse"], r"$\sigma_{zz}$ NRMSE"),
        (axes[2], "force_imbalance_fraction", GATES["force_imbalance"], "force imbalance"),
    ]:
        axis.barh(y, [float(row[key]) for row in matrix_rows])
        axis.axvline(gate, color="black", linestyle="--", linewidth=1)
        axis.set_title(title)
        axis.grid(axis="x", alpha=0.25)
        axis.set_yticks(y, labels if axis is axes[0] else [])
        axis.invert_yaxis()
    fig.savefig(FIGURE_ROOT / "experiment_matrix.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 5), constrained_layout=True)
    axes[0].barh(y, [float(row["interface_szz_rmse"]) for row in matrix_rows], label=r"$J_n$")
    axes[0].barh(y, [float(row["interface_txz_rmse"]) for row in matrix_rows], alpha=0.7, label=r"$J_s$")
    axes[0].axvline(GATES["interface_szz_rmse"], color="black", linestyle="--", linewidth=1)
    axes[0].set_yticks(y, labels)
    axes[0].invert_yaxis()
    axes[0].set_title("Interface traction RMSE")
    axes[0].legend()
    axes[1].barh(y, [max(float(row["interface_ux_rmse"]), float(row["interface_uz_rmse"])) for row in matrix_rows])
    axes[1].axvline(GATES["interface_u_rmse"], color="black", linestyle="--", linewidth=1)
    axes[1].set_yticks(y, [])
    axes[1].invert_yaxis()
    axes[1].set_title("Maximum displacement-jump RMSE")
    for axis in axes:
        axis.grid(axis="x", alpha=0.25)
    fig.savefig(FIGURE_ROOT / "interface_strategy_comparison.png", dpi=180)
    plt.close(fig)


def make_hash_manifest() -> None:
    paths = (
        sorted((ROOT / "configs").rglob("*.yaml"))
        + sorted((ROOT / "src").glob("*.py"))
        + sorted((ROOT / "tests").glob("*.py"))
        + sorted((ROOT / "results").rglob("effective_config.yaml"))
        + sorted((ROOT / "results").rglob("validation_points.npz"))
        + sorted((ROOT / "results").rglob("validation_collocation.npz"))
        + sorted(CHECKPOINT_ROOT.glob("*.pt"))
    )
    with (ROOT / "RUN_HASHES.sha256").open("w") as handle:
        for path in paths:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            handle.write(f"{digest}  {path.relative_to(ROOT)}\n")


if __name__ == "__main__":
    aggregate()
