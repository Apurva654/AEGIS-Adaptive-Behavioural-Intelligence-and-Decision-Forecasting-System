"""Event surprise and top-three next-event forecast artifact generation."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence
import math

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from aegis.core.interfaces import SequenceModel


def score_events_and_forecast(
    model: SequenceModel,
    tokens: pd.DataFrame,
    token_strings: dict[int, str],
    top_k: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score each token from preceding same-entity/split tokens and forecast top-k.

    Model training is the caller's responsibility. Outputs retain canonical contract
    columns; held-out unknown token IDs are scored as the trained UNK ID when present.
    """
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    required = {"ts", "entity_id", "token_id", "split"}
    missing = required - set(tokens.columns)
    if missing:
        raise ValueError(f"Tokens missing scoring columns: {sorted(missing)}")
    ordered = tokens.copy()
    ordered["ts"] = pd.to_datetime(ordered["ts"], utc=True, errors="raise")
    ordered = ordered.sort_values(["entity_id", "split", "ts"], kind="mergesort")
    event_rows: list[dict] = []
    forecast_rows: list[dict] = []
    for (entity, split), group in ordered.groupby(["entity_id", "split"], sort=True):
        history: list[int] = []
        for row in group.to_dict("records"):
            probabilities = _predict(model, history, str(entity))
            actual = int(row["token_id"])
            actual_key = _known_id(actual, probabilities)
            probability = float(probabilities.get(actual_key, 0.0))
            surprise = -math.log(max(probability, 1e-300))
            event_rows.append({"ts": row["ts"], "entity_id": str(entity), "token_id": actual,
                               "p_actual": probability, "surprise": surprise})
            ranked = sorted(probabilities.items(), key=lambda item: (-item[1], item[0]))[:top_k]
            for rank, (token_id, prob) in enumerate(ranked, start=1):
                forecast_rows.append({"entity_id": str(entity), "ts": row["ts"], "rank": rank,
                                      "token_str": token_strings.get(token_id, str(token_id)), "prob": float(prob)})
            history.append(actual)
    return (
        pd.DataFrame(event_rows, columns=["ts", "entity_id", "token_id", "p_actual", "surprise"]),
        pd.DataFrame(forecast_rows, columns=["entity_id", "ts", "rank", "token_str", "prob"]),
    )


def write_parquet_artifact(frame: pd.DataFrame, path: str | Path, dataset: str) -> Path:
    """Write a canonical B1 parquet table with its provenance marker."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(frame, preserve_index=False)
    metadata = dict(table.schema.metadata or {})
    metadata[b"dataset"] = dataset.encode("utf-8")
    pq.write_table(table.replace_schema_metadata(metadata), output)
    return output


def _predict(model: SequenceModel, sequence: Sequence[int], entity: str) -> dict[int, float]:
    method = getattr(model, "predict_next_for_entity", None)
    result = method(sequence, entity) if callable(method) else model.predict_next(sequence)
    return {int(token): float(prob) for token, prob in result.items()}


def _known_id(actual: int, distribution: dict[int, float]) -> int:
    if actual in distribution:
        return actual
    if 0 in distribution:
        return 0
    return min(distribution) if distribution else actual
