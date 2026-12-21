"""Configuration loading and validation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class AegisConfig:
    """Validated runtime configuration."""

    raw: dict[str, Any]

    def __getitem__(self, key: str) -> Any:
        return self.raw[key]


def load_config(path: str | Path) -> AegisConfig:
    """Load and validate a YAML configuration file."""
    config_path = Path(path)
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Configuration must be a YAML mapping")
    _validate(data)
    return AegisConfig(data)


def _validate(data: dict[str, Any]) -> None:
    required = {"seed", "paths", "window_size", "split_dates", "user_subset_size", "risk_weights", "model"}
    missing = required - data.keys()
    if missing:
        raise ValueError(f"Missing configuration keys: {sorted(missing)}")
    if not isinstance(data["seed"], int):
        raise ValueError("seed must be an integer")
    if not isinstance(data["window_size"], int) or data["window_size"] <= 0:
        raise ValueError("window_size must be a positive integer")
    if not isinstance(data["user_subset_size"], int) or data["user_subset_size"] <= 0:
        raise ValueError("user_subset_size must be a positive integer")
    weights = data["risk_weights"]
    if not isinstance(weights, dict) or set(weights) != {"seq", "if"}:
        raise ValueError("risk_weights must contain seq and if")
    if abs(float(weights["seq"]) + float(weights["if"]) - 1.0) > 1e-9:
        raise ValueError("risk_weights must sum to 1")
    if not isinstance(data["split_dates"], dict) or set(data["split_dates"]) != {"train_end", "validation_end"}:
        raise ValueError("split_dates must contain train_end and validation_end")

