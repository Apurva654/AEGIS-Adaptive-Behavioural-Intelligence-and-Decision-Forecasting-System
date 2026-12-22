"""I1/I2 contract and routing checks against generated local artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import pytest

from aegis.integration import DATASET, run_integration
from aegis.scoring.risk_combiner import MeanRiskCombiner
from app.data import ArtifactError, load_table
from streamlit.testing.v1 import AppTest


def test_risk_combiner_validates_normalized_inputs() -> None:
    assert MeanRiskCombiner().combine(0.2, 0.8) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        MeanRiskCombiner().combine(float("nan"), 0.5)
    with pytest.raises(ValueError):
        MeanRiskCombiner().combine(1.1, 0.5)


def test_missing_required_model_artifact_fails_clearly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("aegis.integration.ROOT", tmp_path / "results")
    with pytest.raises(FileNotFoundError, match="Required trained artifact is missing"):
        run_integration(tmp_path / "new")


def test_generated_cert_artifacts_match_contract_and_split_provenance() -> None:
    root = Path("artifacts/results/integration_i1")
    summary = json.loads((root / "results.json").read_text(encoding="utf-8"))
    assert summary["dataset"] == DATASET
    assert summary["source_types"] == ["logon", "device", "file"]
    assert summary["http_available"] is False and summary["email_available"] is False
    assert summary["excluded_training_events"] == 919
    assert summary["split_boundaries"] == json.loads(Path("artifacts/results/b1_cert_corrected/results.json").read_text())["split_boundaries"]
    expected = {
        "events": ["ts", "entity_id", "source", "host", "activity", "attrs", "dataset"],
        "labels": ["entity_id", "start", "end", "scenario", "stealth"],
        "tokens": ["ts", "entity_id", "token_id", "token_str", "gap_seconds", "split"],
        "scores_event": ["ts", "entity_id", "token_id", "p_actual", "surprise"],
        "scores_day": ["entity_id", "day", "seq_score", "if_score", "risk", "rank", "top_reason"],
        "forecasts": ["entity_id", "ts", "rank", "token_str", "prob"],
    }
    for name, columns in expected.items():
        path = root / f"{name}.parquet"
        frame = pd.read_parquet(path)
        assert frame.columns.tolist() == columns
        assert len(frame) == summary["artifact_rows"][name]
        assert (pq.read_schema(path).metadata or {})[b"dataset"] == b"CERT r4.2"
    examples = json.loads((root / "evidence_examples.json").read_text(encoding="utf-8"))
    assert examples["dataset"] == DATASET
    assert len(examples["evidence"]) == summary["evidence_example_count"] == 10
    assert examples["evidence"][0]["flagged_moment"]["ref"].startswith("events.parquet")
    assert examples["evidence"][0]["reasons"]
    assert examples["evidence"][0]["top_forecasts"]


def test_dashboard_routes_cert_to_integrated_outputs_and_missing_artifacts_fail(tmp_path: Path) -> None:
    events = load_table("events", dataset="CERT r4.2")
    assert not events.empty
    assert set(events.dataset) == {"CERT r4.2"}
    with pytest.raises(ArtifactError, match="Missing scores_day"):
        load_table("scores_day", artifact_dir=str(tmp_path), dataset="CERT r4.2")


def test_i2_evaluation_names_real_source_and_marks_forecasts_unavailable() -> None:
    report = json.loads(Path("artifacts/results/integration_i2/evaluation_report.json").read_text(encoding="utf-8"))
    assert report["dataset"] == "CERT r4.2"
    assert report["test_period_insiders"]["count"] > 0
    assert report["forecast_calibration"]["status"] == "unavailable"
    assert any("canonical forecast schema" in item for item in report["coverage_limits"])


def test_dashboard_pages_load_integrated_cert_artifacts() -> None:
    for page in (
        "app/main.py",
        "app/pages/1_Risk_Ranking.py",
        "app/pages/2_User_Timeline.py",
        "app/pages/3_Evidence.py",
        "app/pages/4_Live_Replay.py",
        "app/pages/5_Methodology_and_Limits.py",
    ):
        app = AppTest.from_file(page).run(timeout=60)
        assert not app.exception, page
        assert not app.error, (page, [error.proto.body for error in app.error])
