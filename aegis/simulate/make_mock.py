"""Generate small deterministic artifacts for UI and contract development."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from aegis.core.config import load_config

DATASET = "mock"


def _write_parquet(frame: pd.DataFrame, path: Path) -> None:
    """Write a table with the dataset marker in file metadata."""
    table = pa.Table.from_pandas(frame, preserve_index=False)
    metadata = dict(table.schema.metadata or {})
    metadata[b"dataset"] = DATASET.encode("utf-8")
    pq.write_table(table.replace_schema_metadata(metadata), path, compression="snappy")


def _events(users: list[str], rng: np.random.Generator) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    activities = ["auth", "file_read", "process_start", "remote_login", "archive_create"]
    for hour in range(24):
        ts = pd.Timestamp("2025-01-01", tz="UTC") + pd.Timedelta(hours=hour)
        for user_index, user in enumerate(users):
            if rng.random() < 0.34:
                rows.append({
                    "ts": ts,
                    "entity_id": user,
                    "source": "SIMULATED",
                    "host": f"host-{user_index % 6:02d}",
                    "activity": activities[(hour + user_index) % len(activities)],
                    "attrs": json.dumps({"channel": "mock", "count": int(rng.integers(1, 4))}, sort_keys=True),
                    "dataset": DATASET,
                })
    return pd.DataFrame(rows, columns=["ts", "entity_id", "source", "host", "activity", "attrs", "dataset"])


def _labels(users: list[str]) -> pd.DataFrame:
    insider_users = users[-3:]
    rows = [{
        "entity_id": user,
        "start": pd.Timestamp("2025-01-01", tz="UTC"),
        "end": pd.Timestamp("2025-01-02", tz="UTC"),
        "scenario": "simulated_scenario" if user in insider_users else "none",
        "stealth": bool(user in insider_users),
    } for user in users]
    return pd.DataFrame(rows, columns=["entity_id", "start", "end", "scenario", "stealth"])


def _tokens(events: pd.DataFrame) -> pd.DataFrame:
    ordered = events.sort_values(["entity_id", "ts"]).copy()
    ordered["token_str"] = ordered["activity"].astype(str) + ":" + ordered["host"].astype(str)
    ordered["token_id"] = pd.factorize(ordered["token_str"])[0].astype("int64")
    ordered["gap_seconds"] = ordered.groupby("entity_id")["ts"].diff().dt.total_seconds().fillna(0.0)
    ordered["split"] = "train"
    return ordered[["ts", "entity_id", "token_id", "token_str", "gap_seconds", "split"]]


def _scores(tokens: pd.DataFrame, users: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    event = tokens[["ts", "entity_id", "token_id"]].copy()
    event["p_actual"] = np.where(event["token_id"] % 5 == 0, 0.08, 0.42)
    event["surprise"] = -np.log(event["p_actual"])
    daily = pd.DataFrame({"entity_id": users, "day": pd.Timestamp("2025-01-01", tz="UTC")})
    daily["seq_score"] = [0.22 + (index % 7) / 20 for index in range(len(users))]
    daily["if_score"] = [0.18 + (index % 5) / 18 for index in range(len(users))]
    daily["risk"] = 0.6 * daily["seq_score"] + 0.4 * daily["if_score"]
    daily["rank"] = daily["risk"].rank(method="first", ascending=False).astype("int64")
    daily["top_reason"] = np.where(daily["seq_score"] >= daily["if_score"], "sequence surprise", "isolation score")
    forecasts = pd.DataFrame({
        "entity_id": users,
        "ts": pd.Timestamp("2025-01-02", tz="UTC"),
        "rank": 1,
        "token_str": "auth:host-00",
        "prob": 0.62,
    })
    return event, daily, forecasts


def make_mock(config_path: str | Path = "configs/default.yaml", output_dir: str | Path = "artifacts") -> Path:
    """Create contract-compliant MOCK artifacts and return the output directory."""
    config = load_config(config_path)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(config["seed"])
    users = [f"user-{index:03d}" for index in range(1, int(config["user_subset_size"]) + 1)]
    events = _events(users, rng)
    labels = _labels(users)
    tokens = _tokens(events)
    scores_event, scores_day, forecasts = _scores(tokens, users)
    for name, frame in (("events", events), ("labels", labels), ("tokens", tokens), ("scores_event", scores_event), ("scores_day", scores_day), ("forecasts", forecasts)):
        _write_parquet(frame, output / f"{name}.parquet")
    models = output / "models"
    models.mkdir(exist_ok=True)
    (models / "mock_model.json").write_text(json.dumps({"dataset": DATASET, "model": "deterministic_mock", "seed": config["seed"]}, indent=2) + "\n", encoding="utf-8")
    results = {"dataset": DATASET, "users": len(users), "events": len(events), "artifacts": ["events.parquet", "labels.parquet", "tokens.parquet", "scores_event.parquet", "scores_day.parquet", "forecasts.parquet", "models/mock_model.json"]}
    (output / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return output


if __name__ == "__main__":
    print(f"Wrote MOCK artifacts to {make_mock()}")

