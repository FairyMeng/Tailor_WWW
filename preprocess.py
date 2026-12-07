from __future__ import annotations

import glob
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


def _split_codes(length: int, train_ratio: float, val_ratio: float) -> np.ndarray:
    train_end = int(length * train_ratio)
    val_end = int(length * (train_ratio + val_ratio))
    code = np.full(length, 2, dtype=np.int8)
    code[:train_end] = 0
    code[train_end:val_end] = 1
    return code


def _split_by_segment(segment: np.ndarray, train_ratio: float, val_ratio: float) -> np.ndarray:
    out = np.full(len(segment), -1, dtype=np.int8)
    for seg in np.unique(segment):
        idx = np.flatnonzero(segment == seg)
        out[idx] = _split_codes(len(idx), train_ratio, val_ratio)
    return out


def _split_by_time(times: pd.DatetimeIndex, dataset: dict) -> np.ndarray:
    """Assign calendar-date splits with an inclusive start and exclusive boundaries."""
    times = pd.DatetimeIndex(times)
    start = pd.Timestamp(dataset.get("start", times.min()))
    end = pd.Timestamp(dataset.get("end", times.max() + pd.Timedelta(dataset["frequency"])))
    val_start = pd.Timestamp(dataset["val_start"])
    test_start = pd.Timestamp(dataset["test_start"])
    if not start < val_start < test_start < end:
        raise ValueError(f"Expected start < val_start < test_start < end, got {start}, {val_start}, {test_start}, {end}")
    if times.min() < start or times.max() >= end:
        raise ValueError(f"Panel range {times.min()}--{times.max()} falls outside configured range {start}--{end}")
    split = np.full(len(times), -1, dtype=np.int8)
    split[(times >= start) & (times < val_start)] = 0
    split[(times >= val_start) & (times < test_start)] = 1
    split[(times >= test_start) & (times < end)] = 2
    if np.any(split < 0):
        raise ValueError("Some timestamps were not assigned to a calendar split")
    return split


def _knn_adjacency(coords: np.ndarray, k: int) -> np.ndarray:
    n = len(coords)
    adjacency = np.zeros((n, n), dtype=np.float32)
    if n <= 1:
        return adjacency
    scale = np.nanstd(coords, axis=0)
    scale[scale == 0] = 1
    normalized = (coords - np.nanmean(coords, axis=0)) / scale
    distance = ((normalized[:, None, :] - normalized[None, :, :]) ** 2).sum(-1)
    np.fill_diagonal(distance, np.inf)
    for i in range(n):
        neighbors = np.argpartition(distance[i], min(k, n - 1) - 1)[: min(k, n - 1)]
        adjacency[i, neighbors] = 1
    return np.maximum(adjacency, adjacency.T)


def _h3_adjacency(nodes: list[str]) -> np.ndarray:
    import h3

    index = {node: i for i, node in enumerate(nodes)}
    adjacency = np.zeros((len(nodes), len(nodes)), dtype=np.float32)
    for node, i in index.items():
        for neighbor in h3.grid_disk(node, 1):
            j = index.get(neighbor)
            if j is not None and i != j:
                adjacency[i, j] = 1
    return np.maximum(adjacency, adjacency.T)


def _grid_adjacency(height: int, width: int) -> np.ndarray:
    n = height * width
    adjacency = np.zeros((n, n), dtype=np.float32)
    for row in range(height):
        for col in range(width):
            i = row * width + col
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                rr, cc = row + dr, col + dc
                if 0 <= rr < height and 0 <= cc < width:
                    adjacency[i, rr * width + cc] = 1
    return adjacency


def _frame_to_panel(
    frame: pd.DataFrame,
    time_col: str,
    node_col: str,
    value_col: str,
    frequency: str,
    nodes: Iterable | None = None,
    complete_observation: bool = True,
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
) -> tuple[np.ndarray, np.ndarray, pd.DatetimeIndex, list[str]]:
    frame = frame[[time_col, node_col, value_col]].dropna(subset=[time_col, node_col])
    frame[time_col] = pd.to_datetime(frame[time_col])
    frame[node_col] = frame[node_col].astype(str)
    nodes = list(map(str, nodes if nodes is not None else sorted(frame[node_col].unique())))
    start = pd.Timestamp(start if start is not None else frame[time_col].min()).floor(frequency)
    end = pd.Timestamp(end if end is not None else frame[time_col].max()).floor(frequency)
    times = pd.date_range(start, end, freq=frequency)
    node_index = {node: i for i, node in enumerate(nodes)}
    time_index = pd.Series(np.arange(len(times)), index=times)
    row = frame[time_col].dt.floor(frequency).map(time_index)
    col = frame[node_col].map(node_index)
    valid = row.notna() & col.notna()
    values = np.zeros((len(times), len(nodes)), dtype=np.float32)
    np.add.at(
        values,
        (row[valid].astype(int).to_numpy(), col[valid].astype(int).to_numpy()),
        frame.loc[valid, value_col].fillna(0).astype(np.float32).to_numpy(),
    )
    if complete_observation:
        mask = np.ones_like(values, dtype=np.uint8)
    else:
        mask = np.zeros_like(values, dtype=np.uint8)
        mask[row[valid].astype(int).to_numpy(), col[valid].astype(int).to_numpy()] = (
            frame.loc[valid, value_col].notna().astype(np.uint8).to_numpy()
        )
        values[mask == 0] = 0
    return values, mask, times, nodes


def _aggregate_csv(
    files: list[str],
    time_col: str,
    node_builder,
    frequency: str,
    extra_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    counts, coordinate_parts = [], []
    usecols = list(dict.fromkeys([time_col, *extra_cols]))
    for path in files:
        for chunk in pd.read_csv(path, usecols=usecols, chunksize=500_000, low_memory=False):
            chunk[time_col] = pd.to_datetime(chunk[time_col], errors="coerce")
            node, coords = node_builder(chunk)
            chunk = pd.DataFrame({"time": chunk[time_col].dt.floor(frequency), "node": node})
            chunk = chunk.dropna()
            counts.append(chunk.groupby(["time", "node"], observed=True).size().rename("demand"))
            if coords is not None:
                coordinate_parts.append(coords)
    if not counts:
        raise ValueError("No usable trip rows were found")
    aggregate = pd.concat(counts).groupby(level=[0, 1]).sum().reset_index()
    coordinates = (
        pd.concat(coordinate_parts).groupby("node")[["lat", "lon"]].median()
        if coordinate_parts else pd.DataFrame(columns=["lat", "lon"])
    )
    return aggregate, coordinates


def preprocess_hk(config: dict) -> dict:
    dataset, data = config["dataset"], config["data"]
    root = Path(dataset["raw_root"])
    columns = ["h3_index", "date", "hour", "slot", "trip_starts_count"]
    train = pd.read_csv(root / dataset["train_file"], usecols=columns)
    test = pd.read_csv(root / dataset["test_file"], usecols=columns)
    frame = pd.concat([train, test], ignore_index=True)
    frame["time"] = pd.to_datetime(frame["date"]) + pd.to_timedelta(frame["hour"], unit="h") + pd.to_timedelta(frame["slot"], unit="m")
    frame["h3_index"] = frame["h3_index"].astype(str)
    nodes = sorted(frame["h3_index"].unique())
    times = pd.date_range(frame["time"].min(), frame["time"].max(), freq=dataset["frequency"])
    pivot = frame.pivot_table(index="time", columns="h3_index", values="trip_starts_count", aggfunc="first").reindex(index=times, columns=nodes)
    values = pivot.fillna(0).to_numpy(np.float32)
    mask = pivot.notna().to_numpy(np.uint8)
    test_start = pd.Timestamp(test["date"].min())
    val_start = test_start - pd.Timedelta(days=int(dataset["validation_days"]))
    split = np.zeros(len(times), dtype=np.int8)
    split[(times >= val_start) & (times < test_start)] = 1
    split[times >= test_start] = 2
    return dict(values=values, mask=mask, timestamps=times, nodes=nodes,
                adjacency=_h3_adjacency(nodes), segment=np.zeros(len(times), np.int16), split=split)


def _parse_bj_timestamp(raw: bytes | str) -> pd.Timestamp:
    text = raw.decode() if isinstance(raw, bytes) else str(raw)
    date, slot = text[:8], int(text[8:])
    return pd.Timestamp(date) + pd.Timedelta(minutes=(slot - 1) * 30)


def preprocess_beijing(config: dict) -> dict:
    dataset, data = config["dataset"], config["data"]
    root = Path(dataset["raw_root"])
    all_timestamps = np.load(root / dataset["timestamps"], allow_pickle=True)
    if len(dataset["arrays"]) == 1 and not (all_timestamps.dtype == object and len(all_timestamps) == 1):
        all_timestamps = [all_timestamps]
    values, timestamps, segments = [], [], []
    for seg, (name, raw_times) in enumerate(zip(dataset["arrays"], all_timestamps)):
        array = np.load(root / name, mmap_mode="r")
        channel = np.asarray(array[..., int(dataset["target_channel"])], dtype=np.float32)
        values.append(channel.reshape(len(channel), -1))
        timestamps.extend(_parse_bj_timestamp(item) for item in raw_times)
        segments.append(np.full(len(channel), seg, dtype=np.int16))
    values = np.concatenate(values)
    segment = np.concatenate(segments)
    time_index = pd.DatetimeIndex(timestamps)
    split = _split_by_time(time_index, dataset)
    nodes = [f"r{row:02d}c{col:02d}" for row in range(32) for col in range(32)]
    return dict(values=values, mask=np.ones_like(values, np.uint8), timestamps=time_index,
                nodes=nodes, adjacency=_grid_adjacency(32, 32), segment=segment, split=split)


def preprocess_chicago_hourly(config: dict) -> dict:
    """Load the complete, server-aggregated Chicago community-area panel."""
    dataset = config["dataset"]
    root = Path(dataset["raw_root"])
    frame = pd.read_csv(root / dataset["hourly_file"])
    required = {"day", "hour_of_day", "pickup_community_area", "demand"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Chicago hourly file is missing columns: {sorted(missing)}")
    frame["time"] = pd.to_datetime(frame["day"], errors="coerce") + pd.to_timedelta(
        pd.to_numeric(frame["hour_of_day"], errors="coerce"), unit="h"
    )
    frame["node"] = pd.to_numeric(frame["pickup_community_area"], errors="coerce").astype("Int64").astype(str)
    frame["demand"] = pd.to_numeric(frame["demand"], errors="coerce")
    nodes = [str(i) for i in range(1, int(dataset["nodes"]) + 1)]
    start, end = pd.Timestamp(dataset["start"]), pd.Timestamp(dataset["end"])
    values, mask, times, nodes = _frame_to_panel(
        frame, "time", "node", "demand", dataset["frequency"], nodes,
        start=start, end=end - pd.Timedelta(dataset["frequency"]),
    )
    coords = pd.read_csv(root / dataset["coordinates_file"], dtype={"node": str}).set_index("node")
    node_coords = coords.reindex(nodes)[["lat", "lon"]].to_numpy(float)
    if np.isnan(node_coords).any():
        missing_nodes = np.asarray(nodes)[np.isnan(node_coords).any(1)]
        raise ValueError(f"Missing Chicago coordinates for community areas: {missing_nodes.tolist()}")
    split = _split_by_time(times, dataset)
    return dict(values=values, mask=mask, timestamps=times, nodes=nodes,
                adjacency=_knn_adjacency(node_coords, int(dataset["graph_neighbors"])),
                segment=np.zeros(len(times), np.int16), split=split)


def preprocess_chicago(config: dict) -> dict:
    dataset, data = config["dataset"], config["data"]
    root = Path(dataset["raw_root"])
    files = sorted(glob.glob(str(root / dataset["files"])))
    def build(chunk):
        node = chunk["pickup_community_area"].round().astype("Int64").astype(str).replace("<NA>", np.nan)
        coords = pd.DataFrame({"node": node, "lat": chunk["pickup_centroid_latitude"], "lon": chunk["pickup_centroid_longitude"]}).dropna()
        return node, coords
    aggregate, coords = _aggregate_csv(files, "trip_start_timestamp", build, dataset["frequency"],
                                        ["pickup_community_area", "pickup_centroid_latitude", "pickup_centroid_longitude"])
    nodes = [str(i) for i in range(1, int(dataset["nodes"]) + 1)]
    values, mask, times, nodes = _frame_to_panel(aggregate, "time", "node", "demand", dataset["frequency"], nodes)
    node_coords = coords.reindex(nodes)[["lat", "lon"]].to_numpy(float)
    missing = np.isnan(node_coords).any(1)
    node_coords[missing] = np.nanmean(node_coords, axis=0)
    split = _split_by_time(times, dataset) if "val_start" in dataset else _split_codes(len(times), data["train_ratio"], data["val_ratio"])
    return dict(values=values, mask=mask, timestamps=times, nodes=nodes,
                adjacency=_knn_adjacency(node_coords, int(dataset["graph_neighbors"])),
                segment=np.zeros(len(times), np.int16), split=split)


def preprocess_dc(config: dict) -> dict:
    import h3

    dataset, data = config["dataset"], config["data"]
    root = Path(dataset["raw_root"])
    files = sorted(glob.glob(str(root / dataset["files"])))
    def build(chunk):
        lat = pd.to_numeric(chunk["ORIGIN_BLOCK_LATITUDE"], errors="coerce")
        lon = pd.to_numeric(chunk["ORIGIN_BLOCK_LONGITUDE"], errors="coerce")
        valid = lat.between(dataset["latitude_min"], dataset["latitude_max"]) & lon.between(dataset["longitude_min"], dataset["longitude_max"])
        node = pd.Series(np.nan, index=chunk.index, dtype=object)
        node.loc[valid] = [h3.latlng_to_cell(a, b, int(dataset["h3_resolution"])) for a, b in zip(lat[valid], lon[valid])]
        return node, None
    aggregate, _ = _aggregate_csv(files, "ORIGINDATETIME_TR", build, dataset["frequency"],
                                  ["ORIGIN_BLOCK_LATITUDE", "ORIGIN_BLOCK_LONGITUDE"])
    start, end = pd.Timestamp(dataset["start"]), pd.Timestamp(dataset["end"])
    values, mask, times, nodes = _frame_to_panel(
        aggregate, "time", "node", "demand", dataset["frequency"],
        start=start, end=end - pd.Timedelta(dataset["frequency"]),
    )
    split = _split_by_time(times, dataset)
    return dict(values=values, mask=mask, timestamps=times, nodes=nodes, adjacency=_h3_adjacency(nodes),
                segment=np.zeros(len(times), np.int16), split=split)


def _nyc_zone_centers(path: Path) -> dict[str, tuple[float, float]]:
    import shapefile

    reader = shapefile.Reader(str(path))
    fields = [field[0] for field in reader.fields[1:]]
    id_field = "LocationID" if "LocationID" in fields else "OBJECTID"
    index = fields.index(id_field)
    centers = {}
    for record, shape in zip(reader.records(), reader.shapes()):
        xmin, ymin, xmax, ymax = shape.bbox
        centers[str(int(record[index]))] = ((ymin + ymax) / 2, (xmin + xmax) / 2)
    return centers


def preprocess_nyc(config: dict) -> dict:
    dataset, data = config["dataset"], config["data"]
    root = Path(dataset["raw_root"])
    centers = _nyc_zone_centers(root / dataset["zone_shapefile"])
    valid_zone_ids = {int(node) for node in centers}
    parts = []
    start, end = pd.Timestamp(dataset["start"]), pd.Timestamp(dataset["end"])
    for path in sorted(glob.glob(str(root / dataset["files"]))):
        frame = pd.read_parquet(path, columns=["tpep_pickup_datetime", "PULocationID"])
        time = pd.to_datetime(frame["tpep_pickup_datetime"], errors="coerce")
        valid = (time >= start) & (time < end) & frame["PULocationID"].isin(valid_zone_ids)
        part = pd.DataFrame({"time": time[valid].dt.floor(dataset["frequency"]),
                             "node": frame.loc[valid, "PULocationID"].astype(int).astype(str)})
        parts.append(part.groupby(["time", "node"], observed=True).size().rename("demand"))
    aggregate = pd.concat(parts).groupby(level=[0, 1]).sum().reset_index()
    values, mask, times, nodes = _frame_to_panel(aggregate, "time", "node", "demand", dataset["frequency"],
                                                 start=start, end=end - pd.Timedelta(dataset["frequency"]))
    coords = np.array([centers[node] for node in nodes], dtype=float)
    split = _split_by_time(times, dataset)
    return dict(values=values, mask=mask, timestamps=times, nodes=nodes,
                adjacency=_knn_adjacency(coords, int(dataset["graph_neighbors"])),
                segment=np.zeros(len(times), np.int16), split=split)


PREPROCESSORS = {
    "hk_panel": preprocess_hk,
    "taxi_bj": preprocess_beijing,
    "chicago_trips": preprocess_chicago,
    "chicago_hourly": preprocess_chicago_hourly,
    "dc_trips": preprocess_dc,
    "nyc_yellow": preprocess_nyc,
}


def preprocess(config: dict, output: str | Path | None = None) -> Path:
    dataset = config["dataset"]
    result = PREPROCESSORS[dataset["kind"]](config)
    output = Path(output or Path(config["data"]["processed_root"]) / f"{dataset['name']}.npz")
    output.parent.mkdir(parents=True, exist_ok=True)
    timestamps = pd.DatetimeIndex(result.pop("timestamps"))
    nodes = result.pop("nodes")
    np.savez_compressed(
        output,
        **result,
        timestamps=timestamps.view("int64"),
        node_ids=np.asarray(nodes, dtype=str),
    )
    # Profiles depend on both the panel and split-era preprocessing.  Never
    # reuse a cache created from an older version of the processed dataset.
    output.with_name(output.stem + "_profile.npz").unlink(missing_ok=True)
    split_ranges = {}
    for code, name in enumerate(["train", "val", "test"]):
        selected = timestamps[result["split"] == code]
        split_ranges[name] = {
            "start": str(selected.min()) if len(selected) else None,
            "end": str(selected.max()) if len(selected) else None,
        }
    metadata = {
        "dataset": dataset["name"],
        "kind": dataset["kind"],
        "frequency": dataset["frequency"],
        "slots_per_day": dataset["slots_per_day"],
        "slots_per_week": dataset["slots_per_week"],
        "shape": list(result["values"].shape),
        "observed_fraction": float(result["mask"].mean()),
        "date_start": str(timestamps.min()),
        "date_end": str(timestamps.max()),
        "split_counts": {name: int((result["split"] == code).sum()) for code, name in enumerate(["train", "val", "test"])},
        "split_ranges": split_ranges,
    }
    output.with_suffix(".json").write_text(json.dumps(metadata, indent=2))
    return output
