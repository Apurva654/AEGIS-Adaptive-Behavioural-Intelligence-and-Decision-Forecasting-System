"""Boundary-safe next-token sliding windows."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class WindowBatch:
    """Arrays consumed by sequence models."""

    inputs: np.ndarray
    targets: np.ndarray
    entity_ids: np.ndarray
    target_ts: np.ndarray
    splits: np.ndarray


def make_windows(tokens: pd.DataFrame, window_size: int = 20) -> WindowBatch:
    """Create next-token windows within one user and one split only."""
    if window_size <= 0:
        raise ValueError("window_size must be positive")
    required = {"ts", "entity_id", "token_id", "split"}
    missing = required - set(tokens.columns)
    if missing:
        raise ValueError(f"Tokens missing window columns: {sorted(missing)}")
    ordered = tokens.copy()
    ordered["ts"] = pd.to_datetime(ordered["ts"], utc=True, errors="raise")
    ordered = ordered.sort_values(["entity_id", "split", "ts"], kind="mergesort")
    inputs: list[list[int]] = []
    targets: list[int] = []
    entity_ids: list[str] = []
    target_ts: list[np.datetime64] = []
    splits: list[str] = []
    for (entity_id, split), group in ordered.groupby(["entity_id", "split"], sort=True):
        values = group["token_id"].astype("int64").tolist()
        times = group["ts"].tolist()
        for index in range(len(values) - window_size):
            inputs.append(values[index : index + window_size])
            targets.append(values[index + window_size])
            entity_ids.append(str(entity_id))
            target_ts.append(times[index + window_size].to_datetime64())
            splits.append(str(split))
    input_array = np.asarray(inputs, dtype=np.int64)
    if input_array.size == 0:
        input_array = np.empty((0, window_size), dtype=np.int64)
    else:
        input_array = input_array.reshape((-1, window_size))
    return WindowBatch(
        inputs=input_array,
        targets=np.asarray(targets, dtype=np.int64),
        entity_ids=np.asarray(entity_ids, dtype=str),
        target_ts=np.asarray(target_ts, dtype="datetime64[ns]"),
        splits=np.asarray(splits, dtype=str),
    )

