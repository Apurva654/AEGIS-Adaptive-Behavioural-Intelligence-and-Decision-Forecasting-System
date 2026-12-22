"""Cached, contract-aware access to AEGIS artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq
import streamlit as st


ARTIFACT_COLUMNS: dict[str, tuple[str, ...]] = {
    "events": ("ts", "entity_id", "source", "host", "activity", "attrs", "dataset"),
    "labels": ("entity_id", "start", "end", "scenario", "stealth"),
    "tokens": ("ts", "entity_id", "token_id", "token_str", "gap_seconds", "split"),
    "scores_event": ("ts", "entity_id", "token_id", "p_actual", "surprise"),
    "scores_day": ("entity_id", "day", "seq_score", "if_score", "risk", "rank", "top_reason"),
    "forecasts": ("entity_id", "ts", "rank", "token_str", "prob"),
}


class ArtifactError(RuntimeError):
    """An artifact is missing, unreadable, or outside the documented contract."""


def artifact_path(name: str, artifact_dir: str | Path = "artifacts") -> Path:
    if name not in (*ARTIFACT_COLUMNS, "results"):
        raise ArtifactError(f"Unknown AEGIS artifact: {name}")
    suffix = ".json" if name == "results" else ".parquet"
    return _artifact_root(artifact_dir) / f"{name}{suffix}"


def _artifact_root(artifact_dir: str | Path, dataset: str | None = None) -> Path:
    root = Path(artifact_dir)
    if str(root) == "artifacts" and dataset and dataset.casefold() == "cert r4.2":
        integrated = root / "results" / "integration_i1"
        if (integrated / "results.json").is_file():
            return integrated
    return root


@st.cache_data(show_spinner=False)
def load_table(name: str, artifact_dir: str = "artifacts", dataset: str | None = None) -> pd.DataFrame:
    """Load and validate one contract Parquet artifact."""
    if name not in ARTIFACT_COLUMNS:
        raise ArtifactError(f"Unknown table artifact: {name}")
    path = _artifact_root(artifact_dir, dataset) / f"{name}.parquet"
    if not path.is_file():
        raise ArtifactError(f"Missing {name} artifact at {path}. Generate or place a contract-compliant artifact there.")
    try:
        schema = pq.read_schema(path)
        frame = pd.read_parquet(path)
    except Exception as exc:
        raise ArtifactError(f"Could not read {name} artifact at {path}: {exc}") from exc
    missing = [column for column in ARTIFACT_COLUMNS[name] if column not in frame.columns]
    if missing:
        raise ArtifactError(f"{path} is missing required {name} columns: {', '.join(missing)}")
    marker = (schema.metadata or {}).get(b"dataset")
    if not marker:
        raise ArtifactError(f"{path} has no required dataset marker in Parquet metadata.")
    found = marker.decode("utf-8", errors="replace")
    if dataset is not None and found.casefold() != dataset.casefold():
        raise ArtifactError(f"{name} belongs to dataset '{found}', but '{dataset}' is selected.")
    return frame.loc[:, list(ARTIFACT_COLUMNS[name])].copy()


@st.cache_data(show_spinner=False)
def load_results(artifact_dir: str = "artifacts", dataset: str | None = None) -> dict[str, Any]:
    """Load the contract JSON summary, validating its dataset marker."""
    path = _artifact_root(artifact_dir, dataset) / "results.json"
    if not path.is_file():
        raise ArtifactError(f"Missing results artifact at {path}. Generate or place a contract-compliant artifact there.")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ArtifactError(f"Could not read results JSON at {path}: {exc}") from exc
    if not isinstance(value, dict) or not value.get("dataset"):
        raise ArtifactError(f"{path} must be a JSON object with a top-level dataset field.")
    if dataset is not None and str(value["dataset"]).casefold() != dataset.casefold():
        raise ArtifactError(f"results.json belongs to dataset '{value['dataset']}', but '{dataset}' is selected.")
    return value


@st.cache_data(show_spinner=False)
def available_datasets(artifact_dir: str = "artifacts") -> tuple[str, ...]:
    """Return dataset markers discoverable in contract artifacts."""
    markers: set[str] = set()
    root = Path(artifact_dir)
    for name in ARTIFACT_COLUMNS:
        path = root / f"{name}.parquet"
        if not path.is_file() or name == "labels":
            continue
        try:
            marker = (pq.read_schema(path).metadata or {}).get(b"dataset")
            if marker:
                markers.add(marker.decode("utf-8", errors="replace"))
        except Exception:
            continue
    result_path = root / "results.json"
    if result_path.is_file():
        try:
            value = json.loads(result_path.read_text(encoding="utf-8"))
            if isinstance(value, dict) and value.get("dataset"):
                markers.add(str(value["dataset"]))
        except (OSError, json.JSONDecodeError):
            pass
    integrated = Path(artifact_dir) / "results" / "integration_i1" / "results.json"
    if integrated.is_file():
        try:
            value = json.loads(integrated.read_text(encoding="utf-8"))
            if value.get("dataset"):
                markers.add(str(value["dataset"]))
        except (OSError, json.JSONDecodeError):
            pass
    return tuple(sorted(markers, key=lambda value: (value.casefold() != "cert r4.2", value.casefold())))
