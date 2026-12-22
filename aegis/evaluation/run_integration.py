"""Held-out evaluation of the I1 CERT r4.2 outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from aegis.evaluation.evaluate import evaluate_frames


def run_integration_evaluation(
    integration_dir: str | Path = "artifacts/results/integration_i1",
    output_dir: str | Path = "artifacts/results/integration_i2",
) -> dict[str, Any]:
    source, output = Path(integration_dir), Path(output_dir)
    if not (source / "results.json").is_file():
        raise FileNotFoundError(f"I1 integration results are missing: {source / 'results.json'}")
    manifest = json.loads((source / "results.json").read_text(encoding="utf-8"))
    if manifest.get("dataset") != "CERT r4.2":
        raise ValueError("Evaluation requires CERT r4.2 integration outputs")
    scores_day = pd.read_parquet(source / "scores_day.parquet")
    scores_event = pd.read_parquet(source / "scores_event.parquet")
    forecasts = pd.read_parquet(source / "forecasts.parquet")
    labels = pd.read_parquet(source / "labels.parquet")
    config = {"split_dates": {
        "train_end": manifest["split_boundaries"]["train_end_inclusive"],
        "validation_end": manifest["split_boundaries"]["validation_end_inclusive"],
    }}
    result = evaluate_frames(scores_day, scores_event, forecasts, labels, config)
    result["dataset"] = "CERT r4.2"
    result["evaluation_scope"] = "Held-out test user-days from integrated CERT r4.2 artifacts; labels used only here to form evaluation targets."
    result["source_pipeline"] = manifest["pipeline"]
    result["model_metrics_from_training_runs"] = {"b2_gru_test": manifest.get("b2_gru_test")}
    result["coverage_limits"] = [
        "CERT answer intervals are labels for evaluation only; they are not model features.",
        "Forecast top-k, NLL and calibration are unavailable because multiple CERT events can share an entity and timestamp and the canonical forecast schema has no event ID; no actual token target is guessed.",
        "Risk scores are behaviour prioritisation ranks, not probabilities of wrongdoing.",
        "B4 graph features are not claimed to outperform B3 consistently; see the B4 evaluation report for the measured comparison.",
    ]
    output.mkdir(parents=True, exist_ok=True)
    (output / "evaluation_report.json").write_text(json.dumps(result, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    (output / "evaluation_summary.md").write_text(_summary(result), encoding="utf-8")
    return result


def _summary(result: dict[str, Any]) -> str:
    lines = ["# I2 CERT r4.2 evaluation", "", f"Evaluation period: {result['test_period'].get('start')} to {result['test_period'].get('end')}.",
             f"Test-period labelled insiders: {result['test_period_insiders']['count']}.", "", "## Available ranking metrics", ""]
    for name, value in result.get("strategies", {}).items():
        if value.get("status") != "computed":
            lines.append(f"- **{name}:** unavailable ({value.get('reason', 'not computed')}).")
        else:
            lines.append(f"- **{name}:** PR-AUC={value['pr_auc']:.6f}; precision@10={value['precision_at_k']['10']:.6f}; recall@10={value['recall_at_k']['10']:.6f}.")
    lines += ["", "## Forecast metrics", ""]
    for name, value in result.get("sequence_models", {}).items():
        lines.append(f"- **{name}:** top-1={value.get('top_1_accuracy')}; top-3={value.get('top_3_accuracy')}; NLL={value.get('nll')} over {value.get('test_examples')} examples.")
    if not result.get("sequence_models"):
        lines.append("Unavailable: the canonical event and forecast tables cannot disambiguate same-timestamp CERT event targets.")
    lines += ["", "## Limits", ""]
    lines.extend(f"- {item}" for item in result.get("coverage_limits", []))
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    print(json.dumps(run_integration_evaluation(), indent=2, default=str))
