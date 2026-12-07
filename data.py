from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


SPLIT_CODE = {"train": 0, "val": 1, "test": 2}


def calendar_indices(timestamps_ns: np.ndarray, slots_per_day: int) -> np.ndarray:
    timestamps = pd.to_datetime(timestamps_ns)
    minutes_per_slot = 1440 // slots_per_day
    minute = timestamps.hour * 60 + timestamps.minute
    return (timestamps.dayofweek.to_numpy() * slots_per_day + minute.to_numpy() // minutes_per_slot).astype(np.int64)


def normalized_adjacency(adjacency: np.ndarray) -> np.ndarray:
    matrix = adjacency.astype(np.float32).copy()
    matrix += np.eye(len(matrix), dtype=np.float32)
    degree = matrix.sum(1)
    inv_sqrt = np.power(np.maximum(degree, 1e-12), -0.5)
    return inv_sqrt[:, None] * matrix * inv_sqrt[None, :]


def row_adjacency(adjacency: np.ndarray) -> np.ndarray:
    matrix = adjacency.astype(np.float32).copy()
    np.fill_diagonal(matrix, 0)
    return matrix / np.maximum(matrix.sum(1, keepdims=True), 1)


def causal_profiles(
    values: np.ndarray,
    mask: np.ndarray,
    calendar: np.ndarray,
    segment: np.ndarray,
    period: int,
    decay: float,
    shrinkage: float,
    offset: float,
) -> np.ndarray:
    """Compute a past-only time-of-week profile for every slot and node."""
    t_count, n_nodes = values.shape
    output = np.empty((t_count, n_nodes), dtype=np.float32)
    current_segment = None
    for t in range(t_count):
        if current_segment != int(segment[t]):
            local_sum = np.zeros((period, n_nodes), np.float64)
            local_weight = np.zeros((period, n_nodes), np.float64)
            pooled_sum = np.zeros(period, np.float64)
            pooled_weight = np.zeros(period, np.float64)
            node_sum = np.zeros(n_nodes, np.float64)
            node_weight = np.zeros(n_nodes, np.float64)
            global_sum = global_weight = 0.0
            current_segment = int(segment[t])
        tau = int(calendar[t])
        global_mean = global_sum / global_weight if global_weight else offset
        calendar_mean = pooled_sum[tau] / pooled_weight[tau] if pooled_weight[tau] else global_mean
        node_mean = np.divide(node_sum, node_weight, out=np.full(n_nodes, global_mean), where=node_weight > 0)
        pooled = calendar_mean * np.divide(node_mean, max(global_mean, offset))
        profile = (local_sum[tau] + shrinkage * pooled) / (local_weight[tau] + shrinkage)
        output[t] = np.maximum(profile, offset).astype(np.float32)

        observed = mask[t].astype(bool)
        y = values[t].astype(np.float64)
        local_sum[tau] *= decay
        local_weight[tau] *= decay
        local_sum[tau, observed] += y[observed]
        local_weight[tau, observed] += 1
        pooled_sum[tau] = decay * pooled_sum[tau] + y[observed].sum()
        pooled_weight[tau] = decay * pooled_weight[tau] + observed.sum()
        node_sum[observed] += y[observed]
        node_weight[observed] += 1
        global_sum += y[observed].sum()
        global_weight += observed.sum()
    return output


def origin_target_profiles(
    values: np.ndarray,
    calendar: np.ndarray,
    segment: np.ndarray,
    period: int,
    decay: float,
    shrinkage: float,
    offset: float,
    horizon: int,
) -> np.ndarray:
    """Forecast all target-slot baselines from the state at each origin only.

    The earlier ``profile[future]`` lookup is invalid for fixed-origin
    forecasting: profiles at later target slots have already incorporated
    actual counts from earlier target slots.  This array freezes all running
    profile statistics immediately after each origin's observed value.
    """
    t_count, n_nodes = values.shape
    output = np.empty((t_count, horizon, n_nodes), dtype=np.float32)
    current_segment = None
    for t in range(t_count):
        if current_segment != int(segment[t]):
            local_sum = np.zeros((period, n_nodes), np.float64)
            local_weight = np.zeros((period, n_nodes), np.float64)
            pooled_sum = np.zeros(period, np.float64)
            pooled_weight = np.zeros(period, np.float64)
            node_sum = np.zeros(n_nodes, np.float64)
            node_weight = np.zeros(n_nodes, np.float64)
            global_sum = global_weight = 0.0
            current_segment = int(segment[t])
        tau = int(calendar[t])
        y = values[t].astype(np.float64)
        local_sum[tau] *= decay
        local_weight[tau] *= decay
        local_sum[tau] += y
        local_weight[tau] += 1
        pooled_sum[tau] = decay * pooled_sum[tau] + y.sum()
        pooled_weight[tau] = decay * pooled_weight[tau] + n_nodes
        node_sum += y
        node_weight += 1
        global_sum += y.sum()
        global_weight += n_nodes

        global_mean = global_sum / global_weight if global_weight else offset
        node_mean = np.divide(node_sum, node_weight,
                              out=np.full(n_nodes, global_mean), where=node_weight > 0)
        for step in range(horizon):
            future = min(t + step + 1, t_count - 1)
            future_tau = int(calendar[future])
            calendar_mean = (pooled_sum[future_tau] / pooled_weight[future_tau]
                             if pooled_weight[future_tau] else global_mean)
            pooled = calendar_mean * np.divide(node_mean, max(global_mean, offset))
            forecast = (local_sum[future_tau] + shrinkage * pooled) / (local_weight[future_tau] + shrinkage)
            output[t, step] = np.maximum(forecast, offset).astype(np.float32)
    return output


def observation_gaps(mask: np.ndarray, segment: np.ndarray, cap: int) -> tuple[np.ndarray, np.ndarray]:
    gaps = np.empty_like(mask, dtype=np.float32)
    seen = np.empty_like(mask, dtype=np.uint8)
    current_segment = None
    for t in range(len(mask)):
        if current_segment != int(segment[t]):
            gap = np.full(mask.shape[1], cap, dtype=np.float32)
            has_seen = np.zeros(mask.shape[1], dtype=bool)
            current_segment = int(segment[t])
        observed = mask[t].astype(bool)
        gap = np.minimum(gap + 1, cap)
        gap[observed] = 0
        has_seen |= observed
        gaps[t] = gap
        seen[t] = has_seen
    return gaps, seen


@dataclass
class PreparedData:
    values: np.ndarray
    mask: np.ndarray
    timestamps: np.ndarray
    calendar: np.ndarray
    profile: np.ndarray
    residual: np.ndarray
    gap: np.ndarray
    seen: np.ndarray
    adjacency: np.ndarray
    neighbor_adjacency: np.ndarray
    segment: np.ndarray
    split: np.ndarray
    node_ids: np.ndarray
    origin_profile: np.ndarray | None = None


def load_prepared(config: dict, path: str | Path | None = None) -> PreparedData:
    dataset = config["dataset"]
    data_config = config["data"]
    path = Path(path or Path(data_config["processed_root"]) / f"{dataset['name']}.npz")
    raw = np.load(path, allow_pickle=False)
    values = raw["values"].astype(np.float32)
    # Protocol 2026-09-14: the supplied panel is the complete numerical
    # universe.  Empty cells were materialized as zero during preprocessing;
    # there is no trustworthy observation indicator to condition on.
    mask = np.ones_like(values, dtype=np.uint8)
    calendar = calendar_indices(raw["timestamps"], int(dataset["slots_per_day"]))
    cache = path.with_name(path.stem + "_profile_nomask.npz")
    if cache.exists():
        stored = np.load(cache)
        profile, gap, seen = stored["profile"], stored["gap"], stored["seen"]
    else:
        profile = causal_profiles(
            values, mask, calendar, raw["segment"], int(dataset["slots_per_week"]),
            float(data_config["profile_decay"]), float(data_config["profile_shrinkage"]),
            float(data_config["profile_offset"]),
        )
        gap, seen = observation_gaps(mask, raw["segment"], int(data_config["history"]))
        with tempfile.NamedTemporaryFile(prefix=cache.stem + ".", suffix=".npz",
                                         dir=cache.parent, delete=False) as temporary:
            temporary_path = Path(temporary.name)
        try:
            np.savez_compressed(temporary_path, profile=profile, gap=gap, seen=seen)
            os.replace(temporary_path, cache)
        finally:
            temporary_path.unlink(missing_ok=True)
    origin_cache = path.with_name(path.stem + "_origin_profile_nomask_v2.npz")
    if origin_cache.exists():
        origin_profile = np.load(origin_cache)["origin_profile"]
        expected_shape = (len(values), int(data_config["horizon"]), values.shape[1])
        if origin_profile.shape != expected_shape:
            raise ValueError(f"Stale origin profile cache {origin_cache}: {origin_profile.shape} != {expected_shape}")
    else:
        origin_profile = origin_target_profiles(
            values, calendar, raw["segment"], int(dataset["slots_per_week"]),
            float(data_config["profile_decay"]), float(data_config["profile_shrinkage"]),
            float(data_config["profile_offset"]), int(data_config["horizon"]),
        )
        # GPU workers may initialize the same dataset concurrently. Publish a
        # complete cache atomically so no worker reads a half-written archive.
        with tempfile.NamedTemporaryFile(prefix=origin_cache.stem + ".",
                                         suffix=".npz", dir=origin_cache.parent,
                                         delete=False) as temporary:
            temporary_path = Path(temporary.name)
        try:
            np.savez_compressed(temporary_path, origin_profile=origin_profile)
            os.replace(temporary_path, origin_cache)
        finally:
            temporary_path.unlink(missing_ok=True)
    offset = float(data_config["profile_offset"])
    residual = np.zeros_like(values, dtype=np.float32)
    observed = mask.astype(bool)
    residual[observed] = np.log((values[observed] + offset) / (profile[observed] + offset))
    return PreparedData(
        values=values, mask=mask, timestamps=raw["timestamps"], calendar=calendar,
        profile=profile.astype(np.float32), residual=residual, gap=gap.astype(np.float32),
        seen=seen.astype(np.uint8), adjacency=normalized_adjacency(raw["adjacency"]),
        neighbor_adjacency=row_adjacency(raw["adjacency"]),
        segment=raw["segment"], split=raw["split"], node_ids=raw["node_ids"],
        origin_profile=origin_profile,
    )


class DemandWindowDataset(Dataset):
    def __init__(self, data: PreparedData, split: str, history: int, horizon: int):
        if data.origin_profile is None or data.origin_profile.shape[1] < int(horizon):
            raise ValueError("An origin-frozen target profile is required for forecasting")
        self.data = data
        self.history = int(history)
        self.horizon = int(horizon)
        code = SPLIT_CODE[split]
        origins = []
        for origin in range(history - 1, len(data.values) - horizon):
            start, end = origin - history + 1, origin + horizon
            if data.segment[start] != data.segment[end]:
                continue
            if np.all(data.split[origin + 1:end + 1] == code):
                origins.append(origin)
        self.origins = np.asarray(origins, dtype=np.int64)
        if not len(self.origins):
            raise ValueError(f"No {split} windows for history={history}, horizon={horizon}")

    def __len__(self) -> int:
        return len(self.origins)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        origin = int(self.origins[index])
        hist = slice(origin - self.history + 1, origin + 1)
        future = slice(origin + 1, origin + self.horizon + 1)
        return {
            "history_residual": torch.from_numpy(self.data.residual[hist]),
            "history_mask": torch.from_numpy(self.data.mask[hist].astype(np.float32)),
            "history_gap": torch.from_numpy(self.data.gap[hist]),
            "history_calendar": torch.from_numpy(self.data.calendar[hist]),
            "target": torch.from_numpy(self.data.values[future]),
            "target_mask": torch.from_numpy(self.data.mask[future].astype(np.float32)),
            "target_profile": torch.from_numpy(self.data.origin_profile[origin, :self.horizon]),
            "target_calendar": torch.from_numpy(self.data.calendar[future]),
            "initial_gap": torch.from_numpy(self.data.gap[origin]),
            "initial_seen": torch.from_numpy(self.data.seen[origin].astype(np.float32)),
            "origin": torch.tensor(origin, dtype=torch.long),
        }
