"""Training-frozen, source-typed temporal user-PC graph features."""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
import pandas as pd

GRAPH_FEATURES = [
    "graph_unseen_user",
    "graph_daily_distinct_pcs",
    "graph_daily_user_pc_events",
    "graph_daily_logon_events",
    "graph_daily_device_events",
    "graph_daily_file_events",
    "graph_new_pair_count",
    "graph_new_pair_event_count",
    "graph_new_typed_edge_count",
    "graph_rare_pair_event_count",
    "graph_mean_pair_rarity",
    "graph_max_pair_rarity",
    "graph_mean_pair_training_frequency",
    "graph_mean_log_frequency_change",
    "graph_max_abs_log_frequency_change",
]
SOURCE_TYPES = ("logon", "device", "file")


def exact_observable_mask(events: pd.DataFrame, details: dict[tuple[str, str], tuple[str, pd.Timestamp]]) -> pd.Series:
    """Use corrected B1's exact (source, raw ID) mapping and verify user/time."""
    required = {"source", "_raw_id", "entity_id", "ts"}
    if missing := required - set(events):
        raise ValueError(f"Events missing exact-match fields: {sorted(missing)}")
    result = []
    for row in events[list(required)].to_dict("records"):
        pair = (str(row["source"]).lower(), str(row["_raw_id"]))
        expected = details.get(pair)
        if expected and (str(row["entity_id"]) != expected[0] or pd.Timestamp(row["ts"]) != expected[1]):
            raise ValueError(f"Answer detail mismatch for {pair}")
        result.append(expected is not None)
    return pd.Series(result, dtype=bool)


def build_user_day_graph_features(
    events: pd.DataFrame,
    split: str,
    training_reference: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build typed user-PC edge features, never reading labels.

    Train rows use only eligible events strictly before their calendar day as the
    graph reference. Held-out rows use the supplied frozen eligible training graph.
    """
    required = {"ts", "entity_id", "source", "host", "activity"}
    if missing := required - set(events):
        raise ValueError(f"Events missing graph fields: {sorted(missing)}")
    frame = _normalize_events(events)
    if split == "train":
        if training_reference is not None:
            raise ValueError("Training graph features create their own strict chronological prefixes")
        stats = _empty_statistics()
        rows: list[dict[str, object]] = []
        for day, day_events in frame.groupby("day", sort=True):
            for entity, current in day_events.groupby("entity_id", sort=True):
                rows.append(_features_for_day(str(entity), pd.Timestamp(day), current, stats))
            _update_statistics(stats, day_events)
        return pd.DataFrame(rows, columns=["entity_id", "day", "split", *GRAPH_FEATURES]).sort_values(
            ["split", "day", "entity_id"], kind="mergesort"
        ).reset_index(drop=True)
    elif split in {"validation", "test"}:
        if training_reference is None:
            raise ValueError("Validation/test graph features require frozen training events")
        reference = _normalize_events(training_reference)
        if "split" in reference and not reference.split.eq("train").all():
            raise ValueError("Graph reference must contain training events only")
        stats = _graph_statistics(reference)
    else:
        raise ValueError("split must be train, validation, or test")

    rows: list[dict[str, object]] = []
    for day, day_events in frame.groupby("day", sort=True):
        for entity, current in day_events.groupby("entity_id", sort=True):
            rows.append(_features_for_day(str(entity), pd.Timestamp(day), current, stats))
    return pd.DataFrame(rows, columns=["entity_id", "day", "split", *GRAPH_FEATURES]).sort_values(
        ["split", "day", "entity_id"], kind="mergesort"
    ).reset_index(drop=True)


def _normalize_events(events: pd.DataFrame) -> pd.DataFrame:
    frame = events.copy()
    frame["ts"] = pd.to_datetime(frame.ts, utc=True, errors="raise")
    frame["entity_id"] = frame.entity_id.astype(str)
    frame["source"] = frame.source.astype(str).str.lower()
    frame["host"] = frame.host.fillna("").astype(str).str.strip()
    frame["activity"] = frame.activity.fillna("").astype(str).str.strip().str.casefold()
    frame = frame.loc[frame.source.isin(SOURCE_TYPES) & frame.host.ne("")].copy()
    frame["day"] = frame.ts.dt.floor("D")
    return frame.sort_values(["ts", "entity_id", "host", "source"], kind="mergesort").reset_index(drop=True)


def _graph_statistics(reference: pd.DataFrame) -> dict[str, object]:
    if reference.empty:
        return _empty_statistics()
    pair_counts = reference.groupby(["entity_id", "host"], sort=True).size().to_dict()
    typed_counts = reference.groupby(["entity_id", "host", "source"], sort=True).size().to_dict()
    user_total = reference.groupby("entity_id", sort=True).size().to_dict()
    user_pcs = reference.groupby("entity_id").host.apply(set).to_dict()
    active_days = reference.groupby("entity_id").day.nunique().to_dict()
    return {"pair": pair_counts, "typed": typed_counts, "user_total": user_total,
            "user_pcs": user_pcs, "active_days": active_days}


def _empty_statistics() -> dict[str, object]:
    return {"pair": defaultdict(int), "typed": defaultdict(int), "user_total": defaultdict(int),
            "user_pcs": defaultdict(set), "active_days": defaultdict(set)}


def _update_statistics(stats: dict[str, object], events: pd.DataFrame) -> None:
    pair: dict = stats["pair"]  # type: ignore[assignment]
    typed: dict = stats["typed"]  # type: ignore[assignment]
    user_total: dict = stats["user_total"]  # type: ignore[assignment]
    user_pcs: dict = stats["user_pcs"]  # type: ignore[assignment]
    active_days: dict = stats["active_days"]  # type: ignore[assignment]
    for (user, pc), count in events.groupby(["entity_id", "host"], sort=False).size().items():
        pair[(user, pc)] += int(count)
        user_pcs[user].add(pc)
    for (user, pc, source), count in events.groupby(["entity_id", "host", "source"], sort=False).size().items():
        typed[(user, pc, source)] += int(count)
    day_value = events.day.iloc[0]
    for user, count in events.groupby("entity_id", sort=False).size().items():
        user_total[user] += int(count)
        active_days[user].add(day_value)


def _features_for_day(entity: str, day: pd.Timestamp, current: pd.DataFrame, stats: dict[str, object]) -> dict[str, object]:
    pair_counts: dict[tuple[str, str], int] = stats["pair"]  # type: ignore[assignment]
    typed_counts: dict[tuple[str, str, str], int] = stats["typed"]  # type: ignore[assignment]
    user_total: dict[str, int] = stats["user_total"]  # type: ignore[assignment]
    user_pcs: dict[str, int] = stats["user_pcs"]  # type: ignore[assignment]
    active_days: dict[str, int] = stats["active_days"]  # type: ignore[assignment]
    pairs = current.groupby("host", sort=True).size().to_dict()
    typed = current.groupby(["host", "source"], sort=True).size().to_dict()
    unseen_user = entity not in user_total
    total = int(len(current))
    new_pairs = [pc for pc in pairs if pair_counts.get((entity, pc), 0) == 0]
    new_typed = sum(1 for pc, source in typed if typed_counts.get((entity, pc, source), 0) == 0)
    rare_events = sum(count for pc, count in pairs.items() if pair_counts.get((entity, pc), 0) == 1)
    rarity: list[float] = []
    changes: list[float] = []
    frequencies: list[float] = []
    for pc, current_count in pairs.items():
        prior_count = int(pair_counts.get((entity, pc), 0))
        if not unseen_user:
            k_value = user_pcs[entity]
            days_value = active_days[entity]
            k = len(k_value) if isinstance(k_value, (set, frozenset)) else int(k_value)
            days = len(days_value) if isinstance(days_value, (set, frozenset)) else int(days_value)
            denominator = int(user_total[entity]) + k
            rarity.append(-math.log((prior_count + 1) / denominator))
            mean_daily = prior_count / days
            changes.append(math.log1p(current_count) - math.log1p(mean_daily))
            frequencies.append(float(prior_count))
    return {
        "entity_id": entity, "day": day, "split": str(current.split.iloc[0]) if "split" in current else "train",
        "graph_unseen_user": int(unseen_user),
        "graph_daily_distinct_pcs": int(len(pairs)),
        "graph_daily_user_pc_events": total,
        "graph_daily_logon_events": int(current.source.eq("logon").sum()),
        "graph_daily_device_events": int(current.source.eq("device").sum()),
        "graph_daily_file_events": int(current.source.eq("file").sum()),
        "graph_new_pair_count": int(len(new_pairs)),
        "graph_new_pair_event_count": int(sum(pairs[pc] for pc in new_pairs)),
        "graph_new_typed_edge_count": int(new_typed),
        "graph_rare_pair_event_count": int(rare_events),
        "graph_mean_pair_rarity": float(np.mean(rarity)) if rarity else 0.0,
        "graph_max_pair_rarity": float(max(rarity)) if rarity else 0.0,
        "graph_mean_pair_training_frequency": float(np.mean(frequencies)) if frequencies else 0.0,
        "graph_mean_log_frequency_change": float(np.mean(changes)) if changes else 0.0,
        "graph_max_abs_log_frequency_change": float(max((abs(value) for value in changes), default=0.0)),
    }
