"""Post-training one-sided interface-offset sensitivity (no FEM involved)."""

from __future__ import annotations

import argparse
import csv
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from .evaluate import interface_diagnostics, load_config
from .models import TwoLayerPINN


def run(run_dir: Path, output: Path, epsilons_m: tuple[float, ...]) -> None:
    config = load_config(run_dir / "effective_config.yaml")
    model = TwoLayerPINN(config).to(dtype=torch.float64)
    checkpoint = torch.load(run_dir / "best_model.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    width = float(config["geometry"]["width_m"])
    x = np.linspace(-width / 2, width / 2, 1001)
    rows = []
    for epsilon in epsilons_m:
        current = deepcopy(config)
        current["interface"]["epsilon_m"] = epsilon
        data = interface_diagnostics(model, current, x, "paired")
        row = {"epsilon_m": epsilon}
        for component in ("ux", "uz", "szz", "txz"):
            metrics = data[f"interface_{component}_metrics"]
            row[f"{component}_rmse_star"] = metrics["rmse_star"]
            row[f"{component}_max_star"] = metrics["max_star"]
        rows.append(row)
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epsilons-m", type=float, nargs="+", default=[0.00025, 0.0005, 0.001])
    args = parser.parse_args()
    run(args.run_dir, args.output, tuple(args.epsilons_m))


if __name__ == "__main__":
    main()
