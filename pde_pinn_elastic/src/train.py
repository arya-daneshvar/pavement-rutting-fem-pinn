from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import random
import time
from pathlib import Path

import numpy as np
import psutil
import torch
import yaml

from .collocation import generate_collocation
from .config import config_hash, load_config
from .losses import compute_losses
from .manufactured_solution import run_manufactured_training
from .materials import stack_from_config
from .network import build_network
from .nondimensional import Scales


def select_device(config: dict) -> torch.device:
    requested = str(config["training"].get("device", "cpu"))
    precision = str(config["training"].get("precision", "float64"))
    if requested == "mps" and precision == "float64":
        raise ValueError("PyTorch MPS does not reliably support float64; use CPU or explicitly select float32")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is unavailable")
    return torch.device(requested)


def estimate_resources(config: dict, model: torch.nn.Module, stack) -> dict:
    parameters = sum(parameter.numel() for parameter in model.parameters())
    counts = config["collocation"]["train"]
    points = int(counts["interior_per_layer"]) * len(stack.layers)
    points += 3 * int(counts["boundary"]) + 2 * int(counts["surface"])
    points += 2 * int(counts["interface"]) * max(len(stack.layers) - 1, 0)
    # Higher derivatives retain several activation/gradient tensors. This is a
    # conservative planning estimate, not measured peak RSS.
    estimated_mb = parameters * 8 * 8 / 2**20 + points * 8 * 48 * 20 / 2**20
    return {"parameter_count": parameters, "train_points_per_resample": points, "estimated_peak_memory_mb": estimated_mb}


def _weights_for_stage(stage: dict) -> dict[str, float]:
    keys = ("equilibrium", "surface", "bottom", "sides", "interface_u", "interface_t", "force")
    return {key: float(stage.get("weights", {}).get(key, 0.0)) for key in keys}


def train(
    config_path: str | Path,
    output_dir: str | Path,
    *,
    resume: bool = False,
    seed_override: int | None = None,
    collocation_scale: float = 1.0,
    neurons_override: int | None = None,
) -> dict:
    config = load_config(config_path)
    if seed_override is not None:
        config["experiment"]["seed"] = int(seed_override)
    if collocation_scale != 1.0:
        if collocation_scale <= 0:
            raise ValueError("collocation_scale must be positive")
        for group in ("train", "validation"):
            for key in ("interior_per_layer", "surface", "boundary", "interface", "force"):
                config["collocation"][group][key] = max(
                    0 if key == "interface" else 2,
                    int(round(config["collocation"][group][key] * collocation_scale)),
                )
    if neurons_override is not None:
        config["network"]["neurons"] = int(neurons_override)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    effective_config = {key: value for key, value in config.items() if not key.startswith("_")}
    (output / "effective_config.yaml").write_text(
        yaml.safe_dump(effective_config, sort_keys=False), encoding="utf-8"
    )
    seed = int(config["experiment"]["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    dtype = torch.float64 if config["training"].get("precision", "float64") == "float64" else torch.float32
    torch.set_default_dtype(dtype)
    device = select_device(config)
    stack = stack_from_config(config)
    scales = Scales.from_config(config)
    model = build_network(config, len(stack.layers)).to(device=device, dtype=dtype)
    resource_estimate = estimate_resources(config, model, stack)
    validation = generate_collocation(config, stack, scales, seed=seed + 991, validation=True)
    validation.save(output / "validation_collocation.npz", seed + 991)
    checkpoint_path = output / "checkpoint.pt"
    history_path = output / "convergence.csv"
    start_stage = 0
    global_epoch = 0
    history: list[dict[str, float | int | str]] = []
    if resume and checkpoint_path.exists():
        saved = torch.load(checkpoint_path, map_location=device, weights_only=False)
        if saved["config_hash"] != config_hash(config):
            raise ValueError("checkpoint configuration hash does not match")
        model.load_state_dict(saved["model_state"])
        start_stage = int(saved.get("next_stage", 0))
        global_epoch = int(saved.get("global_epoch", 0))
        if history_path.exists():
            import pandas as pd
            history = pd.read_csv(history_path).to_dict("records")
    process = psutil.Process(os.getpid())
    initial_rss = process.memory_info().rss
    peak_rss = initial_rss
    started = time.perf_counter()
    log_every = int(config["training"].get("log_every", 25))
    resample_every = int(config["collocation"].get("resample_every", 25))
    patience_limit = int(config["training"].get("early_stopping_patience", 20))

    stages = config["training"]["stages"]
    for stage_index, stage in enumerate(stages[start_stage:], start=start_stage):
        best_validation = float("inf")
        best_state = None
        weights = _weights_for_stage(stage)
        optimizer = torch.optim.Adam(
            model.parameters(), lr=float(stage.get("learning_rate", config["training"]["learning_rate"]))
        )
        patience = 0
        train_points = None
        for stage_epoch in range(1, int(stage["epochs"]) + 1):
            global_epoch += 1
            if train_points is None or (stage_epoch - 1) % resample_every == 0:
                train_points = generate_collocation(
                    config, stack, scales, seed=seed + stage_index * 100000 + stage_epoch
                )
            model.train()
            bundle = compute_losses(model, train_points, config, stack, scales, weights, dtype=dtype, device=device)
            if not torch.isfinite(bundle.total):
                raise FloatingPointError(f"non-finite loss at stage {stage_index + 1}, epoch {stage_epoch}")
            optimizer.zero_grad(set_to_none=True)
            bundle.total.backward()
            clip = config["training"].get("gradient_clip")
            if clip is not None:
                gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float(clip))
            else:
                gradient_norm = torch.sqrt(sum(
                    torch.sum(parameter.grad.square()) for parameter in model.parameters() if parameter.grad is not None
                ))
            optimizer.step()
            peak_rss = max(peak_rss, process.memory_info().rss)

            if stage_epoch == 1 or stage_epoch % log_every == 0 or stage_epoch == int(stage["epochs"]):
                model.eval()
                validation_bundle = compute_losses(
                    model, validation, config, stack, scales, weights, dtype=dtype, device=device
                )
                row = {
                    "stage": str(stage["name"]), "stage_index": stage_index + 1,
                    "stage_epoch": stage_epoch, "global_epoch": global_epoch,
                    "wall_seconds": time.perf_counter() - started,
                    "rss_mb": process.memory_info().rss / 2**20,
                    "gradient_norm": float(gradient_norm.detach()),
                    **{f"train_{key}": value for key, value in bundle.scalar_log().items()},
                    **{f"validation_{key}": value for key, value in validation_bundle.scalar_log().items()},
                }
                history.append(row)
                score = float(validation_bundle.total.detach())
                if score < best_validation * (1.0 - 1e-5):
                    best_validation = score
                    best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                    patience = 0
                else:
                    patience += 1
                with history_path.open("w", newline="", encoding="utf-8") as handle:
                    writer = csv.DictWriter(handle, fieldnames=list(history[0]))
                    writer.writeheader()
                    writer.writerows(history)
                torch.save(
                    {"model_state": model.state_dict(), "config_hash": config_hash(config),
                     "next_stage": stage_index, "global_epoch": global_epoch, "seed": seed},
                    checkpoint_path,
                )
                if patience >= patience_limit:
                    break
        if best_state is not None:
            model.load_state_dict(best_state)
        torch.save(
            {"model_state": model.state_dict(), "config_hash": config_hash(config),
             "next_stage": stage_index + 1, "global_epoch": global_epoch, "seed": seed},
            checkpoint_path,
        )

    lbfgs_config = config["training"].get("lbfgs", {})
    if bool(lbfgs_config.get("enabled", False)):
        fixed_points = generate_collocation(config, stack, scales, seed=seed + 777777)
        final_weights = _weights_for_stage(stages[-1])
        optimizer = torch.optim.LBFGS(
            model.parameters(),
            lr=float(lbfgs_config.get("learning_rate", 0.5)),
            max_iter=int(lbfgs_config.get("max_iterations", 100)),
            history_size=int(lbfgs_config.get("history_size", 50)),
            tolerance_grad=float(lbfgs_config.get("tolerance_grad", 1e-9)),
            tolerance_change=float(lbfgs_config.get("tolerance_change", 1e-12)),
            line_search_fn="strong_wolfe",
        )
        closure_calls = 0

        def closure():
            nonlocal closure_calls
            closure_calls += 1
            optimizer.zero_grad(set_to_none=True)
            current = compute_losses(
                model, fixed_points, config, stack, scales, final_weights,
                dtype=dtype, device=device,
            )
            if not torch.isfinite(current.total):
                raise FloatingPointError("non-finite L-BFGS loss")
            current.total.backward()
            return current.total

        optimizer.step(closure)
        global_epoch += closure_calls
        validation_bundle = compute_losses(
            model, validation, config, stack, scales, final_weights, dtype=dtype, device=device
        )
        history.append({
            "stage": "lbfgs_polish", "stage_index": len(stages) + 1,
            "stage_epoch": closure_calls, "global_epoch": global_epoch,
            "wall_seconds": time.perf_counter() - started,
            "rss_mb": process.memory_info().rss / 2**20,
            "gradient_norm": float("nan"),
            **{f"validation_{key}": value for key, value in validation_bundle.scalar_log().items()},
        })
        # CSV rows from Adam have more columns; use the union and leave
        # non-applicable L-BFGS training entries blank.
        fieldnames = list(dict.fromkeys(key for row in history for key in row))
        with history_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader(); writer.writerows(history)

    final_weights = _weights_for_stage(stages[-1])
    final_bundle = compute_losses(model, validation, config, stack, scales, final_weights, dtype=dtype, device=device)
    torch.save(
        {"model_state": model.state_dict(), "config_hash": config_hash(config), "next_stage": len(stages),
         "global_epoch": global_epoch, "seed": seed, "architecture": config["network"]["architecture"]},
        output / "best_model.pt",
    )
    manifest = {
        "case": config["experiment"]["name"], "seed": seed, "device": str(device),
        "dtype": str(dtype), "architecture": config["network"]["architecture"],
        "uses_fem_internal_fields_in_training": False,
        "training_data": "PDE, constitutive, boundary, interface, and global-balance residuals only",
        "config_hash": config_hash(config), "config_path": str(Path(config_path).resolve()),
        "wall_seconds": time.perf_counter() - started,
        "peak_rss_delta_mb": (peak_rss - initial_rss) / 2**20,
        "resource_estimate": resource_estimate,
        "platform": platform.platform(), "torch_version": torch.__version__,
        "final_validation": final_bundle.scalar_log(),
    }
    (output / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--manufactured", action="store_true")
    parser.add_argument("--epochs", type=int, default=800)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--collocation-scale", type=float, default=1.0)
    parser.add_argument("--neurons", type=int)
    args = parser.parse_args()
    if args.manufactured:
        result = run_manufactured_training(args.output, epochs=args.epochs)
    else:
        if args.config is None:
            parser.error("--config is required unless --manufactured is used")
        result = train(
            args.config,
            args.output,
            resume=args.resume,
            seed_override=args.seed,
            collocation_scale=args.collocation_scale,
            neurons_override=args.neurons,
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
