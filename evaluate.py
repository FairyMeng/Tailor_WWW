from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import DemandWindowDataset, load_prepared
from .metrics import MetricAccumulator
from .models import build_model
from .train import move_batch, training_tail_quantile


def final_horizon_mask(target_mask: torch.Tensor) -> torch.Tensor:
    mask = torch.zeros_like(target_mask, dtype=torch.bool)
    mask[:, -1] = target_mask[:, -1].bool()
    return mask


def residual_persistence_prediction(
    anchor_prediction: torch.Tensor,
    target: torch.Tensor,
    target_mask: torch.Tensor,
    observed_slots: int,
    decay: float,
) -> torch.Tensor:
    """Correct an issued forecast with the latest available signed residual."""
    prediction = anchor_prediction.clone()
    if observed_slots <= 0:
        return prediction
    batch, horizon, nodes = target.shape
    latest_index = torch.full((batch, nodes), -1, dtype=torch.long, device=target.device)
    latest_residual = torch.zeros((batch, nodes), dtype=target.dtype, device=target.device)
    for step in range(min(observed_slots, horizon)):
        observed = target_mask[:, step].bool()
        residual = target[:, step] - anchor_prediction[:, step]
        latest_index = torch.where(observed, torch.full_like(latest_index, step), latest_index)
        latest_residual = torch.where(observed, residual, latest_residual)
    for step in range(observed_slots, horizon):
        lag = step - latest_index
        correction = latest_residual * torch.pow(
            torch.as_tensor(decay, dtype=target.dtype, device=target.device), lag,
        )
        prediction[:, step] = torch.where(latest_index >= 0, prediction[:, step] + correction, prediction[:, step])
    return prediction


def shifted_origin_batch(data, origins: torch.Tensor, history: int, horizon: int, shift: int) -> dict[str, torch.Tensor]:
    """Build a rolling-origin batch while padding only unscored trailing target slots."""
    rows = []
    length = len(data.values)
    for raw_origin in origins.detach().cpu().tolist():
        origin = int(raw_origin) + int(shift)
        hist_idx = np.arange(origin - history + 1, origin + 1)
        future_idx = np.arange(origin + 1, min(origin + horizon + 1, length))
        if len(future_idx) < horizon:
            future_idx = np.pad(future_idx, (0, horizon - len(future_idx)), mode="edge")
        rows.append((origin, hist_idx, future_idx))
    def stack(field, indices):
        return torch.from_numpy(np.stack([getattr(data, field)[idx] for idx in indices]))
    history_indices = [row[1] for row in rows]
    future_indices = [row[2] for row in rows]
    origin_indices = np.asarray([row[0] for row in rows])
    return {
        "history_residual": stack("residual", history_indices),
        "history_mask": stack("mask", history_indices).float(),
        "history_gap": stack("gap", history_indices),
        "history_calendar": stack("calendar", history_indices),
        "target": stack("values", future_indices),
        "target_mask": stack("mask", future_indices).float(),
        "target_profile": torch.from_numpy(np.stack([
            data.origin_profile[int(origin), :horizon] for origin in origin_indices
        ])),
        "target_calendar": stack("calendar", future_indices),
        "initial_gap": torch.from_numpy(data.gap[origin_indices]),
        "initial_seen": torch.from_numpy(data.seen[origin_indices].astype(np.float32)),
        "origin": torch.from_numpy(origin_indices).long(),
    }


@torch.no_grad()
def evaluate_one(
    config: dict,
    model_name: str,
    seed: int,
    checkpoint: str | Path | None = None,
    processed_path: str | Path | None = None,
) -> list[dict]:
    data = load_prepared(config, processed_path)
    history, horizon = int(config["data"]["history"]), int(config["data"]["horizon"])
    test_set = DemandWindowDataset(data, "test", history, horizon)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loader = DataLoader(
        test_set, batch_size=int(config["evaluation"]["batch_size"]), shuffle=False,
        num_workers=int(config["training"]["num_workers"]), pin_memory=device.type == "cuda",
        persistent_workers=int(config["training"]["num_workers"]) > 0,
    )
    quantile = training_tail_quantile(data, float(config["training"]["tail_quantile"]))
    model = None
    if model_name != "historical_average":
        model = build_model(model_name, data, config).to(device)
        checkpoint = Path(checkpoint or Path(config["experiment"]["output_root"]) / config["dataset"]["name"] / model_name / f"seed_{seed}" / "best.pt")
        state = torch.load(checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(state["model_state"])
        quantile = float(state["residual_quantile"])
        model.eval()

    prefixes = [] if model_name != "tailor" else [
        int(value) for value in config["evaluation"]["online_prefixes"] if int(value) < horizon
    ]
    accumulator = {"offline": MetricAccumulator(quantile, float(config["data"]["profile_offset"]))}
    for prefix in prefixes:
        accumulator[f"offline_m{prefix}"] = MetricAccumulator(quantile, float(config["data"]["profile_offset"]))
        accumulator[f"online_m{prefix}"] = MetricAccumulator(quantile, float(config["data"]["profile_offset"]))

    # Compute the offline forecast once per batch and reuse it for every
    # matched suffix.  Each online prefix still receives its own filtered pass.
    for raw in loader:
        batch = move_batch(raw, device)
        batch_size = batch["target"].shape[0]
        no_reveal = torch.zeros(batch_size, dtype=torch.long, device=device)
        if model is None:
            offline_output = {"mean": batch["target_profile"]}
        else:
            offline_output = model(batch, reveal_steps=no_reveal)
        accumulator["offline"].update(offline_output, batch, no_reveal)
        for prefix in prefixes:
            score_from = torch.full((batch_size,), prefix, dtype=torch.long, device=device)
            accumulator[f"offline_m{prefix}"].update(offline_output, batch, score_from)
            reveal = torch.full((batch_size,), prefix, dtype=torch.long, device=device)
            online_output = model(batch, reveal_steps=reveal)
            accumulator[f"online_m{prefix}"].update(online_output, batch, score_from)

    rows = []
    setting_order = ["offline"] + [name for prefix in prefixes for name in (f"offline_m{prefix}", f"online_m{prefix}")]
    for setting in setting_order:
        rows.append({
            "dataset": config["dataset"]["name"], "model": model_name, "seed": seed,
            "setting": setting, **accumulator[setting].compute(),
        })
    output_dir = Path(config["experiment"]["output_root"]) / config["dataset"]["name"] / model_name / f"seed_{seed}"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(json.dumps(rows, indent=2))
    return rows
