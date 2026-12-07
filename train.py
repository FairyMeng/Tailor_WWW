from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import DemandWindowDataset, PreparedData, load_prepared
from .losses import point_loss, tailor_loss
from .models import build_model
from .extended_backbones import EXTENDED_BACKBONES


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def move_batch(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def training_tail_quantile(data: PreparedData, quantile: float) -> float:
    selected = (data.split == 0)[:, None] & data.mask.astype(bool)
    return float(np.quantile(data.residual[selected], quantile))


@torch.no_grad()
def validation_loss(model, loader, model_name: str, device, residual_quantile: float, config: dict) -> float:
    model.eval()
    absolute_error, weight = 0.0, 0
    max_batches = int(config["training"].get("max_validation_batches", 0))
    for batch_index, raw in enumerate(loader, start=1):
        batch = move_batch(raw, device)
        reveal = torch.zeros(batch["target"].shape[0], dtype=torch.long, device=device)
        output = model(batch, reveal_steps=reveal)
        observed = batch["target_mask"].bool()
        batch_weight = int(observed.sum().item())
        absolute_error += float((output["mean"] - batch["target"]).abs()[observed].sum())
        weight += batch_weight
        if max_batches and batch_index >= max_batches:
            break
    return absolute_error / max(weight, 1)


def train_one(config: dict, model_name: str, seed: int, processed_path: str | Path | None = None) -> Path:
    supported = {"gru", "gcn_gru", "stid", "staeformer", "adformer", "tailor",
                 *EXTENDED_BACKBONES}
    if model_name not in supported:
        raise ValueError(f"Unknown trainable model: {model_name}")
    seed_everything(seed)
    data = load_prepared(config, processed_path)
    history, horizon = int(config["data"]["history"]), int(config["data"]["horizon"])
    train_set = DemandWindowDataset(data, "train", history, horizon)
    val_set = DemandWindowDataset(data, "val", history, horizon)
    train_config = config["training"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loader_args = dict(
        batch_size=int(train_config["batch_size"]), num_workers=int(train_config["num_workers"]),
        pin_memory=device.type == "cuda", persistent_workers=int(train_config["num_workers"]) > 0,
    )
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_set, shuffle=True, generator=generator, **loader_args)
    val_loader = DataLoader(val_set, shuffle=False, **loader_args)
    model = build_model(model_name, data, config).to(device)
    initialization = None
    generic_initialization = train_config.get("init_checkpoint")
    if generic_initialization and model_name != "tailor":
        initialization = Path(str(generic_initialization))
        if not initialization.exists():
            raise FileNotFoundError(f"Initialization checkpoint does not exist: {initialization}")
        source = torch.load(initialization, map_location=device, weights_only=False)
        if source.get("model_name") != model_name:
            raise ValueError(
                f"Expected a {model_name} initialization checkpoint, found {source.get('model_name')!r}"
            )
        model.load_state_dict(source["model_state"], strict=True)
    if model_name == "tailor":
        configured_checkpoint = train_config.get("tailor_init_checkpoint")
        initialization_model = train_config.get("tailor_init_model")
        if configured_checkpoint:
            initialization = Path(str(configured_checkpoint))
        elif initialization_model:
            initialization = (
                Path(config["experiment"]["output_root"])
                / config["dataset"]["name"]
                / str(initialization_model)
                / f"seed_{seed}"
                / "best.pt"
            )
        if initialization is not None and not initialization.exists():
            raise FileNotFoundError(
                f"TAILOR requires the same-seed {initialization_model or 'base'} checkpoint: "
                f"{initialization}. Train the base model before TAILOR."
            )
    if initialization is not None and model_name == "tailor":
        source = torch.load(initialization, map_location=device, weights_only=False)
        expected_model = str(train_config.get("tailor_init_model", ""))
        if expected_model and source.get("model_name") != expected_model:
            raise ValueError(
                f"Expected a {expected_model} initialization checkpoint, found "
                f"{source.get('model_name')!r} in {initialization}"
            )
        backbone_state = {
            key.removeprefix("backbone."): value
            for key, value in source["model_state"].items()
            if key.startswith("backbone.")
        }
        model.backbone.load_state_dict(backbone_state, strict=True)
        if bool(train_config.get("freeze_tailor_backbone", False)):
            for parameter in model.backbone.parameters():
                parameter.requires_grad_(False)
            if bool(train_config.get("train_tailor_state_projections", False)):
                for name, parameter in model.backbone.named_parameters():
                    if name.startswith(("history_projection", "future_projection")) or \
                            ".history_projection." in name or ".future_projection." in name:
                        parameter.requires_grad_(True)
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=float(train_config["learning_rate"]),
        weight_decay=float(train_config["weight_decay"]),
    )
    amp_enabled = bool(train_config["amp"]) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    residual_quantile = training_tail_quantile(data, float(train_config["tail_quantile"]))
    output_dir = Path(config["experiment"]["output_root"]) / config["dataset"]["name"] / model_name / f"seed_{seed}"
    output_dir.mkdir(parents=True, exist_ok=True)
    best_path = output_dir / "best.pt"
    best_val, epochs_without_gain = float("inf"), 0
    history_rows = []
    started = time.time()

    epochs = int(train_config.get("tailor_epochs", train_config["epochs"])) if model_name == "tailor" else int(train_config["epochs"])
    patience = int(train_config.get("tailor_patience", train_config["patience"])) if model_name == "tailor" else int(train_config["patience"])
    for epoch in range(1, epochs + 1):
        model.train()
        running, batches = 0.0, 0
        for raw in train_loader:
            batch = move_batch(raw, device)
            optimizer.zero_grad(set_to_none=True)
            if model_name == "tailor":
                reveal = torch.randint(0, horizon, (batch["target"].shape[0],), device=device)
            else:
                reveal = torch.zeros(batch["target"].shape[0], dtype=torch.long, device=device)
            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                output = model(batch, reveal_steps=reveal)
                if model_name == "tailor":
                    loss, _ = tailor_loss(output, batch, reveal, residual_quantile, config)
                else:
                    loss, _ = point_loss(output, batch, residual_quantile, config)
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Non-finite training loss for {config['dataset']['name']}/{model_name}/"
                    f"seed_{seed} at epoch {epoch}, batch {batches + 1}"
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(train_config["grad_clip"]))
            scaler.step(optimizer)
            scaler.update()
            running += float(loss.detach())
            batches += 1
            if batches >= int(train_config["max_batches_per_epoch"]):
                break
        val = validation_loss(model, val_loader, model_name, device, residual_quantile, config)
        if not np.isfinite(val):
            raise FloatingPointError(
                f"Non-finite validation MAE for {config['dataset']['name']}/{model_name}/"
                f"seed_{seed} at epoch {epoch}"
            )
        row = {"epoch": epoch, "train_loss": running / max(batches, 1), "val_loss": val}
        history_rows.append(row)
        print(json.dumps({"dataset": config["dataset"]["name"], "model": model_name, "seed": seed, **row}), flush=True)
        if val < best_val:
            best_val, epochs_without_gain = val, 0
            torch.save({
                "model_state": model.state_dict(), "model_name": model_name, "seed": seed,
                "residual_quantile": residual_quantile, "config": config, "epoch": epoch,
                "validation_loss": val,
            }, best_path)
        else:
            epochs_without_gain += 1
            if epochs_without_gain >= patience:
                break

    manifest = {
        "dataset": config["dataset"]["name"], "model": model_name, "seed": seed,
        "best_validation_loss": best_val, "epochs_run": len(history_rows),
        "checkpoint_selection_metric": "validation_overall_mae",
        "peak_point_weight": (
            float(train_config.get("peak_point_weight", 0.0)) if model_name != "tailor" else None
        ),
        "runtime_seconds": time.time() - started, "device": str(device),
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "trainable_parameter_count": sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
        "initialization_checkpoint": str(initialization) if initialization else None,
        "backbone_frozen": bool(train_config.get("freeze_tailor_backbone", False)) if model_name == "tailor" else False,
        "tailor_backbone": config["model"].get("tailor_backbone") if model_name == "tailor" else None,
        "centered_state_correction": (
            bool(config["model"].get("centered_state_correction", False))
            if model_name == "tailor" else None
        ),
        "state_evidence_head": (
            bool(config["model"].get("state_evidence_head", False))
            if model_name == "tailor" else None
        ),
        "direct_corrector": (
            bool(config["model"].get("direct_corrector", False))
            if model_name == "tailor" else None
        ),
        "state_prior": (
            float(config["model"].get("state_prior", 0.10))
            if model_name == "tailor" else None
        ),
        "tail_point_weight": (
            float(train_config.get("lambda_tail_point", 0.0))
            if model_name == "tailor" else None
        ),
        "state_event_weight": (
            float(train_config.get("lambda_state", 0.0))
            if model_name == "tailor" else None
        ),
        "state_recall_weight": (
            float(train_config.get("lambda_state_recall", 0.0))
            if model_name == "tailor" else None
        ),
        "state_rank_weight": (
            float(train_config.get("lambda_state_rank", 0.0))
            if model_name == "tailor" else None
        ),
        "severity_weight": (
            float(train_config.get("lambda_severity", 0.0))
            if model_name == "tailor" else None
        ),
        "contextual_increases": (
            bool(config["model"].get("contextual_increases", True))
            if model_name == "tailor" else None
        ),
        "state_projections_trainable": (
            bool(train_config.get("train_tailor_state_projections", False))
            if model_name == "tailor" else None
        ),
        "history": history_rows,
    }
    (output_dir / "training.json").write_text(json.dumps(manifest, indent=2))
    return best_path
