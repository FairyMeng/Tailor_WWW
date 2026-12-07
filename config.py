from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


def _merge(base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    out = deepcopy(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = deepcopy(value)
    return out


def load_config(dataset: str, config_dir: str | Path | None = None) -> dict[str, Any]:
    config_dir = Path(config_dir or Path(__file__).resolve().parents[2] / "configs")
    with (config_dir / "common.yaml").open() as handle:
        common = yaml.safe_load(handle)
    path = Path(dataset)
    if path.suffix not in {".yaml", ".yml"}:
        path = config_dir / f"{dataset}.yaml"
    with path.open() as handle:
        specific = yaml.safe_load(handle)
    return _merge(common, specific)


def apply_overrides(config: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    config = deepcopy(config)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Override must have key=value form: {item}")
        dotted, raw = item.split("=", 1)
        value = yaml.safe_load(raw)
        target = config
        parts = dotted.split(".")
        for key in parts[:-1]:
            target = target.setdefault(key, {})
        target[parts[-1]] = value
    return config
