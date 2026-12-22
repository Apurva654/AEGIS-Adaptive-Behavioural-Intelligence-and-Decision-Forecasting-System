"""Pure replay-state helpers for the Live Replay page."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class ReplayData:
    """Prepared chronological test-period stream and fixed score lookup."""

    events: pd.DataFrame
    risk_by_user_day: dict[tuple[str, pd.Timestamp], float]
    prepared_entity_ids: tuple[str, ...]
    alert_threshold: float


def prepare_replay(events: pd.DataFrame, scores_day: pd.DataFrame, results: dict[str, Any], validation_end: pd.Timestamp) -> ReplayData:
    """Filter events to the test period and build a fixed risk lookup."""
    frame = events.copy()
    frame["ts"] = pd.to_datetime(frame["ts"], utc=True, errors="coerce")
    frame = frame.dropna(subset=["ts"]).copy()
    scores = scores_day.copy()
    scores["day"] = pd.to_datetime(scores["day"], utc=True, errors="coerce").dt.normalize()
    if "split" in scores.columns:
        test_days = set(scores.loc[scores["split"].eq("test"), "day"].dropna())
    else:
        test_days = set(scores.loc[scores["day"] > validation_end.normalize(), "day"].dropna())
    if test_days:
        frame = frame[frame["ts"].dt.normalize().isin(test_days)]
    else:
        frame = frame.iloc[0:0]
    frame = frame.sort_values(["ts", "entity_id"], kind="mergesort").reset_index(drop=True)
    lookup: dict[tuple[str, pd.Timestamp], float] = {}
    if "risk" in scores.columns:
        for row in scores.dropna(subset=["day", "risk"]).itertuples():
            lookup[(str(row.entity_id), pd.Timestamp(row.day))] = float(row.risk)
    threshold = float(scores["risk"].dropna().quantile(0.75)) if "risk" in scores.columns and scores["risk"].notna().any() else 1.0
    prepared = results.get("test_period_insiders", {}).get("entity_ids", []) if isinstance(results, dict) else []
    entities = tuple(str(entity) for entity in prepared if str(entity) in set(frame["entity_id"].astype(str)))
    return ReplayData(frame, lookup, entities, threshold)


def advance_index(index: int, batch_size: int, total: int) -> int:
    """Advance a replay cursor without exceeding the stream."""
    return min(max(index, 0) + max(batch_size, 1), max(total, 0))


def update_buffer(buffer: deque[dict[str, Any]], rows: pd.DataFrame, max_events: int = 20) -> deque[dict[str, Any]]:
    """Append event records while keeping only the latest per-user window."""
    updated = deque(buffer, maxlen=max_events)
    for row in rows.to_dict("records"):
        updated.append(row)
    return updated


def user_risk(data: ReplayData, entity_id: str, timestamp: pd.Timestamp) -> float | None:
    """Return the fixed stored daily risk for a replayed user event."""
    return data.risk_by_user_day.get((str(entity_id), timestamp.normalize()))

