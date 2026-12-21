"""Contract tests for generated mock artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import pytest
from pandas.api.types import is_bool_dtype, is_float_dtype, is_integer_dtype, is_string_dtype

from aegis.simulate.make_mock import make_mock


EXPECTED = {
    "events": ["ts", "entity_id", "source", "host", "activity", "attrs", "dataset"],
    "labels": ["entity_id", "start", "end", "scenario", "stealth"],
    "tokens": ["ts", "entity_id", "token_id", "token_str", "gap_seconds", "split"],
    "scores_event": ["ts", "entity_id", "token_id", "p_actual", "surprise"],
    "scores_day": ["entity_id", "day", "seq_score", "if_score", "risk", "rank", "top_reason"],
    "forecasts": ["entity_id", "ts", "rank", "token_str", "prob"],
}


@pytest.fixture()
def mock_dir(tmp_path: Path) -> Path:
    return make_mock("configs/default.yaml", tmp_path / "artifacts")


def test_mock_artifacts_have_exact_columns_and_dataset_marker(mock_dir: Path) -> None:
    for name, columns in EXPECTED.items():
        path = mock_dir / f"{name}.parquet"
        assert path.exists()
        assert list(pd.read_parquet(path).columns) == columns
        assert pq.read_schema(path).metadata[b"dataset"] == b"mock"
    result = json.loads((mock_dir / "results.json").read_text(encoding="utf-8"))
    assert result["dataset"] == "mock"
    assert json.loads((mock_dir / "models" / "mock_model.json").read_text(encoding="utf-8"))["dataset"] == "mock"


def test_mock_artifact_dtypes(mock_dir: Path) -> None:
    expected = {
        "events": {"entity_id": is_string_dtype, "source": is_string_dtype, "dataset": is_string_dtype},
        "labels": {"entity_id": is_string_dtype, "stealth": is_bool_dtype},
        "tokens": {"token_id": is_integer_dtype, "gap_seconds": is_float_dtype},
        "scores_event": {"token_id": is_integer_dtype, "p_actual": is_float_dtype, "surprise": is_float_dtype},
        "scores_day": {"rank": is_integer_dtype, "risk": is_float_dtype},
        "forecasts": {"rank": is_integer_dtype, "prob": is_float_dtype},
    }
    for name, checks in expected.items():
        frame = pd.read_parquet(mock_dir / f"{name}.parquet")
        for column, dtype in checks.items():
            assert dtype(frame[column].dtype)


def test_labels_are_not_features() -> None:
    source = Path("aegis/simulate/make_mock.py").read_text(encoding="utf-8")
    assert "labels" in source
    assert "_tokens(events" in source

