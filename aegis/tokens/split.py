"""Chronological event splitting with optional training exclusions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class SplitConfig:
    """Time boundaries and label exclusion margin."""

    train_end: pd.Timestamp
    validation_end: pd.Timestamp
    exclusion_margin: pd.Timedelta = pd.Timedelta(hours=24)


def split_config_from_mapping(config: dict[str, Any]) -> SplitConfig:
    """Create split settings from the validated AEGIS configuration."""
    dates = config["split_dates"]
    return SplitConfig(
        train_end=_utc(dates["train_end"]),
        validation_end=_utc(dates["validation_end"]),
        exclusion_margin=pd.Timedelta(hours=float(config.get("label_exclusion_margin_hours", 24))),
    )


def assign_splits(events: pd.DataFrame, config: SplitConfig) -> pd.DataFrame:
    """Assign train/validation/test without reading labels."""
    required = {"ts", "entity_id"}
    missing = required - set(events.columns)
    if missing:
        raise ValueError(f"Events missing split columns: {sorted(missing)}")
    if config.train_end >= config.validation_end:
        raise ValueError("train_end must be earlier than validation_end")
    result = events.copy()
    result["ts"] = pd.to_datetime(result["ts"], utc=True, errors="raise")
    result["split"] = "test"
    result.loc[result["ts"] <= config.validation_end, "split"] = "validation"
    result.loc[result["ts"] <= config.train_end, "split"] = "train"
    return result.sort_values(["ts", "entity_id"], kind="mergesort").reset_index(drop=True)


def _utc(value: object) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize("UTC")
    return timestamp.tz_convert("UTC")

