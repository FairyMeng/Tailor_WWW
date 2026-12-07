from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def collect_results(output_root: str | Path, destination: str | Path | None = None) -> Path:
    output_root = Path(output_root)
    rows = []
    for path in output_root.glob("*/*/seed_*/metrics.json"):
        rows.extend(json.loads(path.read_text()))
    if not rows:
        raise FileNotFoundError(f"No metrics.json files below {output_root}")
    frame = pd.DataFrame(rows)
    metric_columns = [column for column in frame.columns if column not in {"dataset", "model", "seed", "setting", "Count", "TailCount"}]
    grouped = frame.groupby(["dataset", "model", "setting"], as_index=False)[metric_columns].agg(["mean", "std"])
    grouped.columns = ["_".join(item).rstrip("_") for item in grouped.columns.to_flat_index()]
    destination = Path(destination or output_root / "main_summary.csv")
    destination.parent.mkdir(parents=True, exist_ok=True)
    grouped.to_csv(destination, index=False)
    frame.to_csv(output_root / "all_runs.csv", index=False)
    return destination
