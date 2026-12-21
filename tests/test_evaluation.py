"""Hand-computed and mock-artifact tests for evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from aegis.evaluation.evaluate import evaluate_artifacts, evaluate_frames


def _fixtures() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    scores_day = pd.DataFrame([
        {"entity_id": "u1", "day": "2025-01-03", "split": "test", "risk": 0.9, "seq_score": 0.8, "if_score": 0.7},
        {"entity_id": "u2", "day": "2025-01-03", "split": "test", "risk": 0.8, "seq_score": 0.7, "if_score": 0.6},
        {"entity_id": "u3", "day": "2025-01-03", "split": "test", "risk": 0.2, "seq_score": 0.3, "if_score": 0.2},
        {"entity_id": "u1", "day": "2025-01-04", "split": "test", "risk": 0.4, "seq_score": 0.3, "if_score": 0.4},
        {"entity_id": "u2", "day": "2025-01-04", "split": "test", "risk": 0.95, "seq_score": 0.9, "if_score": 0.8},
        {"entity_id": "u3", "day": "2025-01-04", "split": "test", "risk": 0.1, "seq_score": 0.2, "if_score": 0.1},
    ])
    labels = pd.DataFrame([
        {"entity_id": "u1", "start": "2025-01-03", "end": "2025-01-03 23:59:59", "scenario": "s1", "stealth_level": "slow"},
        {"entity_id": "u2", "start": "2025-01-04", "end": "2025-01-04 23:59:59", "scenario": "s2", "stealth_level": "loud"},
    ])
    forecasts = pd.DataFrame([
        {"model": "markov", "entity_id": "u1", "ts": "2025-01-03 12:00:00", "rank": 1, "token_str": "A", "prob": 0.8, "actual_token_str": "A"},
        {"model": "markov", "entity_id": "u1", "ts": "2025-01-03 12:00:00", "rank": 2, "token_str": "B", "prob": 0.2, "actual_token_str": "A"},
        {"model": "markov", "entity_id": "u2", "ts": "2025-01-04 12:00:00", "rank": 1, "token_str": "A", "prob": 0.6, "actual_token_str": "B"},
        {"model": "markov", "entity_id": "u2", "ts": "2025-01-04 12:00:00", "rank": 2, "token_str": "B", "prob": 0.4, "actual_token_str": "B"},
    ])
    scores_event = pd.DataFrame({"entity_id": ["u1"], "ts": [pd.Timestamp("2025-01-03 12:00:00", tz="UTC")], "token_id": [1]})
    return scores_day, scores_event, forecasts, labels


def test_hand_computed_ranking_and_forecast_metrics() -> None:
    scores_day, scores_event, forecasts, labels = _fixtures()
    result = evaluate_frames(scores_day, scores_event, forecasts, labels)
    combined = result["strategies"]["combined_risk"]
    assert combined["status"] == "computed"
    assert combined["precision_at_k"]["1"] == 1.0
    assert combined["recall_at_k"]["1"] == 1.0
    assert combined["pr_auc"] == 1.0
    markov = result["sequence_models"]["markov"]
    assert markov["top_1_accuracy"] == 0.5
    assert markov["top_3_accuracy"] == 1.0
    assert markov["nll_examples"] == 2
    assert result["forecast_calibration"]["status"] == "computed"
    assert result["test_period_insiders"]["count"] == 2


def test_mock_artifacts_write_results_without_fabricating_metrics(tmp_path: Path) -> None:
    result_path = tmp_path / "results.json"
    result = evaluate_artifacts(output_path=result_path)
    assert result_path.exists()
    persisted = json.loads(result_path.read_text(encoding="utf-8"))
    assert persisted == result
    assert "caveats" in persisted
    assert persisted["strategies"]["frequency_baseline"]["status"] == "unavailable"


def test_only_evaluation_reads_label_files() -> None:
    token_sources = list(Path("aegis/tokens").glob("*.py"))
    for source_path in token_sources:
        source = source_path.read_text(encoding="utf-8")
        assert "labels.parquet" not in source
        assert "pd.read_parquet(args.labels" not in source

