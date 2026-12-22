"""Label-aware evaluation for AEGIS artifacts.

This is the only production module that reads ``labels.parquet``. Labels are
used for evaluation targets only and never become model or token features.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from aegis.core.config import load_config

K_VALUES = (1, 3, 5, 10, 20, 50)
STRATEGIES = {
    "frequency_baseline": ("frequency", "frequency_score"),
    "markov": ("markov", "markov_score"),
    "gru": ("gru", "gru_score"),
    "isolation_forest": ("if_score", "isolation_forest", "iforest_score"),
    "sequence_score": ("seq_score", "sequence_score"),
    "combined_risk": ("risk", "combined_risk"),
}


def evaluate_artifacts(
    scores_day_path: str | Path = "artifacts/scores_day.parquet",
    scores_event_path: str | Path = "artifacts/scores_event.parquet",
    forecasts_path: str | Path = "artifacts/forecasts.parquet",
    labels_path: str | Path = "artifacts/labels.parquet",
    output_path: str | Path = "artifacts/results.json",
    config_path: str | Path = "configs/default.yaml",
) -> dict[str, Any]:
    """Evaluate available artifacts and write a computed results JSON."""
    scores_day = pd.read_parquet(scores_day_path)
    scores_event = pd.read_parquet(scores_event_path)
    forecasts = pd.read_parquet(forecasts_path)
    labels = _read_labels(labels_path)
    config = load_config(config_path).raw
    result = evaluate_frames(scores_day, scores_event, forecasts, labels, config)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True, default=_json_default) + "\n", encoding="utf-8")
    return result


def evaluate_frames(
    scores_day: pd.DataFrame,
    scores_event: pd.DataFrame,
    forecasts: pd.DataFrame,
    labels: pd.DataFrame,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate in-memory frames; labels are accepted only at this boundary."""
    config = config or {}
    day = _prepare_scores_day(scores_day, config)
    label_frame = _prepare_labels(labels)
    test_day = day[day["split"].eq("test")].copy()
    test_day = _add_targets(test_day, label_frame)
    dataset = _dataset_from_frame(scores_day, "unknown")
    test_period = _test_period(test_day, config)
    evaluation_labels = _labels_overlapping(label_frame, test_period)
    insiders = _test_insiders(evaluation_labels, test_period)
    strategy_results = {
        name: _strategy_result(test_day, evaluation_labels, test_period, aliases)
        for name, aliases in STRATEGIES.items()
    }
    forecasts_result = _forecast_evaluation(forecasts, scores_event, config)
    caveats = _caveats(test_day, insiders, forecasts_result, strategy_results)
    result: dict[str, Any] = {
        "dataset": dataset,
        "test_period": test_period,
        "test_period_insiders": {
            "count": len(insiders),
            "case_study_only": len(insiders) < 5,
            "entity_ids": sorted(insiders),
        },
        "sequence_models": forecasts_result["sequence_models"],
        "forecast_calibration": forecasts_result["calibration"],
        "strategies": strategy_results,
        "stealth_sweep": _stealth_sweep(test_day, evaluation_labels, test_period, STRATEGIES),
        "caveats": caveats,
    }
    return result


def _read_labels(path: str | Path) -> pd.DataFrame:
    """Read labels for evaluation only; no other package module calls this."""
    return pd.read_parquet(path)


def _prepare_scores_day(frame: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    required = {"entity_id", "day"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"scores_day missing columns: {sorted(missing)}")
    result = frame.copy()
    result["day"] = pd.to_datetime(result["day"], utc=True, errors="raise").dt.normalize()
    if "split" not in result.columns:
        train_end, validation_end = _boundaries(config)
        result["split"] = "test"
        result.loc[result["day"] <= validation_end, "split"] = "validation"
        result.loc[result["day"] <= train_end, "split"] = "train"
    return result


def _prepare_labels(frame: pd.DataFrame) -> pd.DataFrame:
    required = {"entity_id", "start", "end"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"labels missing columns: {sorted(missing)}")
    result = frame.copy()
    result["entity_id"] = result["entity_id"].astype(str)
    result["start"] = pd.to_datetime(result["start"], utc=True, errors="raise")
    result["end"] = pd.to_datetime(result["end"], utc=True, errors="raise")
    if "stealth" in result.columns:
        result["positive"] = result["stealth"].map(_truthy)
    elif "scenario" in result.columns:
        result["positive"] = result["scenario"].astype(str).str.lower().ne("none")
    else:
        result["positive"] = True
    return result[result["positive"]].copy()


def _add_targets(scores: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    result = scores.copy()
    result["positive"] = [
        _day_is_labelled(entity_id, day, labels)
        for entity_id, day in zip(result["entity_id"], result["day"], strict=True)
    ]
    return result


def _day_is_labelled(entity_id: object, day: pd.Timestamp, labels: pd.DataFrame) -> bool:
    if labels.empty:
        return False
    day_end = day + pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)
    mask = labels["entity_id"].eq(str(entity_id)) & labels["start"].le(day_end) & labels["end"].ge(day)
    return bool(mask.any())


def _strategy_result(day: pd.DataFrame, labels: pd.DataFrame, period: dict[str, str | None], aliases: tuple[str, ...]) -> dict[str, Any]:
    column = next((candidate for candidate in aliases if candidate in day.columns), None)
    if column is None:
        return {"status": "unavailable", "reason": f"No score column found among {list(aliases)}"}
    scored = day[["entity_id", "day", "positive", column]].copy()
    scored["score"] = pd.to_numeric(scored[column], errors="coerce")
    scored = scored.dropna(subset=["score"])
    if scored.empty:
        return {"status": "unavailable", "reason": f"Score column {column} has no numeric test values"}
    return {
        "status": "computed",
        "score_column": column,
        "alert_budget_curve": _alert_budget_curve(scored, labels),
        "precision_at_k": {str(k): _precision_at_k(scored, k) for k in K_VALUES},
        "recall_at_k": {str(k): _recall_at_k(scored, k) for k in K_VALUES},
        "pr_auc": _pr_auc(scored),
        "delay_days": _delays(scored, labels),
    }


def _alert_budget_curve(scored: pd.DataFrame, labels: pd.DataFrame) -> list[dict[str, Any]]:
    insiders = set(labels["entity_id"])
    denominator = len(insiders)
    curve = []
    for budget in range(1, 51):
        caught: set[str] = set()
        for _, group in scored.groupby("day", sort=True):
            caught.update(group.nlargest(budget, "score")["entity_id"].astype(str))
        curve.append({"n": budget, "insiders_caught": len(caught & insiders), "share_insiders_caught": _safe_div(len(caught & insiders), denominator)})
    return curve


def _precision_at_k(scored: pd.DataFrame, k: int) -> float:
    selected = [group.nlargest(k, "score") for _, group in scored.groupby("day", sort=True)]
    if not selected:
        return 0.0
    chosen = pd.concat(selected, ignore_index=True)
    return _safe_div(int(chosen["positive"].sum()), len(chosen))


def _recall_at_k(scored: pd.DataFrame, k: int) -> float:
    positives = int(scored["positive"].sum())
    if positives == 0:
        return 0.0
    selected = pd.concat([group.nlargest(k, "score") for _, group in scored.groupby("day", sort=True)], ignore_index=True)
    return _safe_div(int(selected["positive"].sum()), positives)


def _pr_auc(scored: pd.DataFrame) -> float:
    ordered = scored.sort_values("score", ascending=False, kind="mergesort")
    positives = int(ordered["positive"].sum())
    if positives == 0:
        return 0.0
    hits = 0
    precision_sum = 0.0
    for rank, positive in enumerate(ordered["positive"].astype(bool), start=1):
        if positive:
            hits += 1
            precision_sum += hits / rank
    return precision_sum / positives


def _delays(scored: pd.DataFrame, labels: pd.DataFrame) -> list[dict[str, Any]]:
    first_alerts = scored.sort_values(["day", "score"], ascending=[True, False], kind="mergesort").groupby("day", as_index=False).first()
    rows = []
    for label in labels.to_dict("records"):
        entity = str(label["entity_id"])
        entity_alerts = first_alerts[
            first_alerts["entity_id"].astype(str).eq(entity)
            & first_alerts["day"].between(pd.Timestamp(label["start"]).normalize(), pd.Timestamp(label["end"]).normalize())
        ]
        if entity_alerts.empty:
            delay = None
        else:
            delay = float((entity_alerts["day"].min() - pd.Timestamp(label["start"]).normalize()).days)
        rows.append({"entity_id": entity, "scenario": str(label.get("scenario", "unknown")), "delay_days": delay})
    return rows


def _forecast_evaluation(forecasts: pd.DataFrame, scores_event: pd.DataFrame, config: dict[str, Any]) -> dict[str, Any]:
    if not {"entity_id", "ts", "rank", "token_str", "prob"}.issubset(forecasts.columns):
        unavailable = {"status": "unavailable", "reason": "forecasts lacks the contract columns"}
        return {"sequence_models": {}, "calibration": unavailable}
    frame = forecasts.copy()
    frame["ts"] = pd.to_datetime(frame["ts"], utc=True, errors="raise")
    _, validation_end = _boundaries(config)
    if "split" in frame.columns:
        frame = frame[frame["split"].eq("test")]
    else:
        frame = frame[frame["ts"] > validation_end]
    model_column = next((column for column in ("model", "sequence_model") if column in frame.columns), None)
    if model_column is None:
        frame["_model"] = "sequence"
        model_column = "_model"
    actual_column = next((column for column in ("actual_token_str", "target_token_str", "actual", "target") if column in frame.columns), None)
    if actual_column is None and "token_str" in scores_event.columns and {"entity_id", "ts"}.issubset(scores_event.columns):
        actuals = scores_event[["entity_id", "ts", "token_str"]].copy()
        actuals["ts"] = pd.to_datetime(actuals["ts"], utc=True, errors="raise")
        frame = frame.merge(actuals.rename(columns={"token_str": "_actual_token_str"}), on=["entity_id", "ts"], how="left")
        actual_column = "_actual_token_str"
    if actual_column is None or frame.empty:
        unavailable = {"status": "unavailable", "reason": "No test forecasts with actual target tokens were provided"}
        return {"sequence_models": {}, "calibration": unavailable}
    models: dict[str, Any] = {}
    correctness: list[tuple[float, bool]] = []
    for model, group in frame.groupby(model_column, sort=True):
        rows = []
        for (_, _), prediction in group.groupby(["entity_id", "ts"], sort=True):
            ordered = prediction.sort_values("rank", kind="mergesort")
            actual = str(ordered[actual_column].iloc[0])
            top = ordered.head(3)
            top_values = top["token_str"].astype(str).tolist()
            correct_top1 = bool(top_values and top_values[0] == actual)
            correct_top3 = actual in top_values
            actual_rows = ordered[ordered["token_str"].astype(str).eq(actual)]
            probability = float(actual_rows["prob"].iloc[0]) if not actual_rows.empty else None
            rows.append((correct_top1, correct_top3, probability))
            if not ordered.empty:
                correctness.append((float(ordered["prob"].iloc[0]), correct_top1))
        valid_nll = [-math.log(max(min(probability, 1.0), 1e-12)) for _, _, probability in rows if probability is not None]
        models[str(model)] = {
            "status": "computed",
            "test_examples": len(rows),
            "top_1_accuracy": _safe_div(sum(row[0] for row in rows), len(rows)),
            "top_3_accuracy": _safe_div(sum(row[1] for row in rows), len(rows)),
            "nll": float(np.mean(valid_nll)) if valid_nll else None,
            "nll_examples": len(valid_nll),
        }
    return {"sequence_models": models, "calibration": _calibration(correctness)}


def _calibration(values: list[tuple[float, bool]]) -> dict[str, Any]:
    if not values:
        return {"status": "unavailable", "reason": "No forecast probabilities with known correctness"}
    bins = []
    total = len(values)
    ece = 0.0
    for index in range(10):
        low, high = index / 10, (index + 1) / 10
        selected = [(prob, correct) for prob, correct in values if (low <= prob < high) or (index == 9 and low <= prob <= high)]
        confidence = float(np.mean([item[0] for item in selected])) if selected else None
        accuracy = float(np.mean([item[1] for item in selected])) if selected else None
        if selected:
            ece += len(selected) / total * abs(confidence - accuracy)
        bins.append({"lower": low, "upper": high, "count": len(selected), "confidence": confidence, "accuracy": accuracy})
    return {"status": "computed", "ece": ece, "bins": bins}


def _stealth_sweep(day: pd.DataFrame, labels: pd.DataFrame, period: dict[str, str | None], strategies: dict[str, tuple[str, ...]]) -> dict[str, Any]:
    stealth_column = next((column for column in ("stealth_level", "stealth") if column in labels.columns), None)
    if stealth_column is None:
        return {"status": "unavailable", "reason": "No stealth label column"}
    rows = []
    for value, group in labels.groupby(stealth_column, dropna=False):
        ids = set(group["entity_id"].astype(str))
        subset = day[day["entity_id"].astype(str).isin(ids)]
        strategy = _strategy_result(subset, group, period, strategies["combined_risk"])
        rows.append({"stealth": str(value), "insiders": len(ids), "combined_risk": strategy})
    return {"status": "computed", "groups": rows}


def _test_period(day: pd.DataFrame, config: dict[str, Any]) -> dict[str, str | None]:
    if day.empty:
        return {"start": None, "end": None}
    return {"start": day["day"].min().isoformat(), "end": day["day"].max().isoformat()}


def _test_insiders(labels: pd.DataFrame, period: dict[str, str | None]) -> list[str]:
    if not period["start"] or labels.empty:
        return []
    start, end = pd.Timestamp(period["start"]), pd.Timestamp(period["end"])
    selected = labels[labels["start"].le(end + pd.Timedelta(days=1)) & labels["end"].ge(start)]
    return sorted(selected["entity_id"].astype(str).unique())


def _labels_overlapping(labels: pd.DataFrame, period: dict[str, str | None]) -> pd.DataFrame:
    """Limit alert-budget denominators to labelled entities overlapping test dates."""
    if not period.get("start") or not period.get("end") or labels.empty:
        return labels.iloc[0:0].copy()
    start = pd.Timestamp(period["start"])
    end = pd.Timestamp(period["end"]) + pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)
    return labels[labels["start"].le(end) & labels["end"].ge(start)].copy()


def _boundaries(config: dict[str, Any]) -> tuple[pd.Timestamp, pd.Timestamp]:
    dates = config.get("split_dates", {})
    train = _utc_timestamp(dates.get("train_end", "1900-01-01"))
    validation = _utc_timestamp(dates.get("validation_end", "1900-01-02"))
    return train, validation


def _utc_timestamp(value: object) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize("UTC")
    return timestamp.tz_convert("UTC")


def _dataset_from_frame(frame: pd.DataFrame, default: str) -> str:
    if "dataset" in frame.columns and not frame["dataset"].dropna().empty:
        return str(frame["dataset"].dropna().iloc[0])
    try:
        metadata = pq.read_schema("artifacts/scores_day.parquet").metadata or {}
        if b"dataset" in metadata:
            return metadata[b"dataset"].decode()
    except (FileNotFoundError, OSError):
        pass
    return default


def _caveats(day: pd.DataFrame, insiders: list[str], forecasts: dict[str, Any], strategies: dict[str, Any]) -> list[str]:
    caveats = [
        "Scores describe behaviour for triage and do not establish guilt; a human analyst decides.",
        "Labels were used only to create evaluation targets and were not used as model or token features.",
        "Unavailable model columns or missing actual forecast targets are reported as unavailable rather than assigned fabricated metrics.",
    ]
    if len(insiders) < 5:
        caveats.append("The test period contains fewer than five labelled insiders; results are case-study only and should not be generalized.")
    if day.empty:
        caveats.append("No test-period user-days were available, so ranking metrics and alert curves are unavailable.")
    if forecasts.get("calibration", {}).get("status") != "computed":
        caveats.append("Forecast calibration requires actual target tokens in the forecast or event artifacts.")
    return caveats


def _truthy(value: object) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y", "t"}


def _safe_div(numerator: int | float, denominator: int | float) -> float:
    return float(numerator / denominator) if denominator else 0.0


def _json_default(value: object) -> object:
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, (pd.Timestamp, pd.Timedelta)):
        return value.isoformat()
    raise TypeError(f"Cannot serialize {type(value).__name__}")

