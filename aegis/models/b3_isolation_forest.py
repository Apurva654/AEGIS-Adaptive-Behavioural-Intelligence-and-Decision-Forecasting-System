"""B3 user-day Isolation Forest scoring for CERT r4.2."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from aegis.adapters.cert import CertAdapter
from aegis.models.corrected_b1 import _target_detail_pairs
from aegis.scoring.event_surprise import write_parquet_artifact
from aegis.tokens.split import SplitConfig, assign_splits

FEATURES = ["total_daily_logons", "after_hours_logons", "distinct_pcs", "device_connection_count", "file_activity_count"]
FEATURE_DEFINITIONS = {
    "total_daily_logons": "Count source=logon rows with activity=Logon per entity and UTC calendar day.",
    "after_hours_logons": "Count source=logon rows with activity=Logon and UTC hour < 06:00 or >= 18:00; 06:00 is in-hours and 18:00 is after-hours.",
    "distinct_pcs": "Distinct non-empty host values across logon, device, and file rows for the entity and UTC calendar day.",
    "device_connection_count": "Count source=device rows per entity and UTC calendar day; each Connect or Disconnect record is one device event.",
    "file_activity_count": "Count source=file rows per entity and UTC calendar day; each file.csv record is one file activity.",
}


class UserDayIsolationForest:
    """Isolation Forest whose public scores increase with anomaly."""

    def __init__(self, n_estimators: int = 100, contamination: float | str = "auto", seed: int = 17) -> None:
        self.n_estimators, self.contamination, self.seed = n_estimators, contamination, seed
        self.model = IsolationForest(n_estimators=n_estimators, contamination=contamination, random_state=seed, n_jobs=1)
        self.fit_user_days: pd.DataFrame | None = None

    def fit(self, features: pd.DataFrame) -> "UserDayIsolationForest":
        if "split" not in features or not features.split.eq("train").all():
            raise ValueError("Isolation Forest may fit training user-days only")
        if features.empty:
            raise ValueError("No eligible training user-days")
        self.fit_user_days = features[["entity_id", "day"]].copy()
        self.model.fit(features[FEATURES].to_numpy(dtype=float))
        return self

    def score(self, features: pd.DataFrame) -> np.ndarray:
        if self.fit_user_days is None:
            raise RuntimeError("Model is not fitted")
        return -self.model.score_samples(features[FEATURES].to_numpy(dtype=float))


def exact_observable_mask(events: pd.DataFrame, details: dict[tuple[str, str], tuple[str, pd.Timestamp]]) -> pd.Series:
    """Match answer details by exact source/raw ID, then verify user and timestamp."""
    result = []
    for row in events[["source", "_raw_id", "entity_id", "ts"]].to_dict("records"):
        pair = (str(row["source"]).lower(), str(row["_raw_id"]))
        expected = details.get(pair)
        if expected is not None and (str(row["entity_id"]) != expected[0] or pd.Timestamp(row["ts"]) != expected[1]):
            raise ValueError(f"Answer detail mismatch for {pair}")
        result.append(expected is not None)
    return pd.Series(result, dtype=bool)


def aggregate_user_days(events: pd.DataFrame, split: str, excluded: pd.Series | None = None) -> pd.DataFrame:
    """Aggregate the five documented features, optionally removing exact event rows first."""
    required = {"ts", "entity_id", "source", "host", "activity"}
    if missing := required - set(events):
        raise ValueError(f"Events missing required fields: {sorted(missing)}")
    frame = events.loc[events.source.isin(["logon", "device", "file"])].copy().reset_index(drop=True)
    frame["ts"] = pd.to_datetime(frame.ts, utc=True, errors="raise")
    frame["entity_id"] = frame.entity_id.astype(str)
    frame["day"] = frame.ts.dt.floor("D")
    frame["host"] = frame.host.fillna("").astype(str).str.strip()
    frame["activity"] = frame.activity.fillna("").astype(str).str.strip().str.casefold()
    frame["_excluded"] = False if excluded is None else excluded.astype(bool).to_numpy()
    frame["_logon"] = frame.source.eq("logon") & frame.activity.eq("logon")
    hours = frame.ts.dt.hour
    frame["_after"] = frame._logon & ((hours < 6) | (hours >= 18))
    frame["_device"] = frame.source.eq("device")
    frame["_file"] = frame.source.eq("file")
    rows = []
    for (entity, day), group in frame.groupby(["entity_id", "day"], sort=True):
        eligible = group.loc[~group._excluded]
        rows.append({"entity_id": entity, "day": day, "split": split,
                     "total_daily_logons": int(eligible._logon.sum()),
                     "after_hours_logons": int(eligible._after.sum()),
                     "distinct_pcs": int(eligible.loc[eligible.host.ne(""), "host"].nunique()),
                     "device_connection_count": int(eligible._device.sum()),
                     "file_activity_count": int(eligible._file.sum()),
                     "eligible_event_count": int(len(eligible)),
                     "excluded_event_count": int(group._excluded.sum())})
    return pd.DataFrame(rows, columns=["entity_id", "day", "split", *FEATURES, "eligible_event_count", "excluded_event_count"])


def run_b3(raw_root: str | Path = "data/raw/cert_r4.2", answers_root: str | Path = "data/raw/cert_answers",
           corrected_root: str | Path = "artifacts/results/b1_cert_corrected",
           original_results_path: str | Path = "artifacts/results/b1_cert/results.json",
           output_root: str | Path = "artifacts/results/b3_isolation_forest", n_estimators: int = 100,
           contamination: float | str = "auto", seed: int = 17) -> dict[str, Any]:
    started = time.perf_counter()
    output = Path(output_root)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing B3 output directory: {output}")
    original = json.loads(Path(original_results_path).read_text(encoding="utf-8"))
    corrected = Path(corrected_root)
    sidecar = pd.read_parquet(corrected / "exclusion_mask.parquet")
    adapter = CertAdapter(raw_root=raw_root, answers_root=answers_root)
    labels = adapter.load_labels()
    users = adapter._select_users(labels)
    events = pd.concat([adapter._read_event_file(source, users) for source in ("logon", "device", "file")], ignore_index=True)
    events = events.sort_values(["ts", "entity_id", "source"], kind="mergesort").reset_index(drop=True)
    details, _, _ = _target_detail_pairs(answers_root)
    observable = exact_observable_mask(events, details)
    split_events = assign_splits(events, SplitConfig(pd.Timestamp(original["split_boundaries"]["train_end_inclusive"]), pd.Timestamp(original["split_boundaries"]["validation_end_inclusive"])))
    excluded = split_events.split.eq("train") & observable
    if int(excluded.sum()) != int(json.loads((corrected / "results.json").read_text())["excluded_train_observables"]):
        raise ValueError("B3 exact exclusion count does not match corrected B1")
    tables = []
    for split in ("train", "validation", "test"):
        mask = split_events.split.eq(split).to_numpy()
        tables.append(aggregate_user_days(split_events.loc[mask].reset_index(drop=True), split, excluded.loc[mask].reset_index(drop=True)))
    all_days = pd.concat(tables, ignore_index=True)
    train_all = all_days.loc[all_days.split.eq("train")].copy()
    train = train_all.loc[train_all.eligible_event_count.gt(0)].copy()
    if int((train_all.excluded_event_count.gt(0) & train_all.eligible_event_count.gt(0)).sum()) != 94:
        raise ValueError("Expected 94 retained mixed user-days under corrected B1 exclusions")
    if int((train_all.excluded_event_count.gt(0) & train_all.eligible_event_count.eq(0)).sum()) != 2:
        raise ValueError("Expected 2 fully excluded training user-days")
    model = UserDayIsolationForest(n_estimators, contamination, seed).fit(train)
    scored = all_days.loc[all_days.split.isin(["validation", "test"])].copy()
    scored["anomaly_score"] = model.score(scored)
    # Exact answer detail user-days are evaluation observables only, never model inputs.
    observable_days = {(str(value[0]), value[1].floor("D")) for value in details.values()}
    scored["exact_annotated_observable"] = [(str(u), pd.Timestamp(d)) in observable_days for u, d in zip(scored.entity_id, scored.day, strict=True)]
    scored["rank"] = scored.groupby("split").anomaly_score.rank(method="first", ascending=False).astype(int)
    scored["review_percentile"] = scored.groupby("split")["rank"].transform(lambda values: values / len(values))
    output.mkdir(parents=True)
    all_days.to_parquet(output / "user_day_features.parquet", index=False)
    train.to_parquet(output / "training_user_day_features.parquet", index=False)
    joblib.dump(model, output / "isolation_forest.joblib")
    (output / "feature_definitions.json").write_text(json.dumps(FEATURE_DEFINITIONS, indent=2) + "\n", encoding="utf-8")
    config = {"dataset": "CERT r4.2", "model": "IsolationForest", "n_estimators": n_estimators, "contamination": contamination, "random_seed": seed, "n_jobs": 1, "score_direction": "higher anomaly_score is more anomalous; score=-score_samples", "features": FEATURES, "fit_scope": "eligible training user-days only", "preprocessing": "none; integer count features passed directly", "split_boundaries": original["split_boundaries"], "exclusion_policy": "exact (source,raw_id) indexed-target matches; train only; remove event before aggregation"}
    (output / "training_config.json").write_text(json.dumps(config, indent=2, default=str) + "\n", encoding="utf-8")
    report = {"dataset": "CERT r4.2", "status": "completed", "config": config, "n_user_days_scored": {}, "score_distribution": {}, "alert_budgets": {}, "top_anomalies": {}, "per_user_summary": {}}
    user_parts = []
    for split in ("validation", "test"):
        part = scored.loc[scored.split.eq(split)].sort_values(["anomaly_score", "entity_id", "day"], ascending=[False, True, True], kind="mergesort")
        write_parquet_artifact(part, output / f"{split}_anomaly_scores.parquet", "CERT r4.2")
        write_parquet_artifact(part, output / f"{split}_ranked_user_days.parquet", "CERT r4.2")
        user = part.groupby("entity_id").agg(user_days=("day", "size"), mean_anomaly_score=("anomaly_score", "mean"), max_anomaly_score=("anomaly_score", "max"), exact_observable_user_days=("exact_annotated_observable", "sum")).reset_index().sort_values("mean_anomaly_score", ascending=False)
        user.insert(0, "split", split)
        user_parts.append(user)
        report["n_user_days_scored"][split] = len(part)
        report["score_distribution"][split] = {"min": float(part.anomaly_score.min()), "q25": float(part.anomaly_score.quantile(.25)), "median": float(part.anomaly_score.median()), "mean": float(part.anomaly_score.mean()), "q75": float(part.anomaly_score.quantile(.75)), "max": float(part.anomaly_score.max())}
        report["top_anomalies"][split] = part.head(min(25, len(part)))[["entity_id", "day", "anomaly_score", *FEATURES, "exact_annotated_observable"]].to_dict("records")
        budgets = {}
        for pct in (1, 5, 10):
            n = max(1, math.ceil(len(part) * pct / 100)) if len(part) else 0
            selected = part.head(n)
            hits = int(selected.exact_annotated_observable.sum())
            total = int(part.exact_annotated_observable.sum())
            budgets[f"top_{pct}_percent"] = {"alerts": n, "annotated_observable_user_days_covered": hits, "all_annotated_observable_user_days": total, "coverage": hits / total if total else None}
        report["alert_budgets"][split] = budgets
        report["per_user_summary"][split] = user.to_dict("records")
    pd.concat(user_parts, ignore_index=True).to_csv(output / "per_user_summaries.csv", index=False)
    report["training_user_days"] = len(train)
    report["training_user_days_with_exclusions_retained"] = int((train.excluded_event_count.gt(0)).sum())
    report["fully_excluded_training_user_days_omitted"] = int((train_all.excluded_event_count.gt(0) & train_all.eligible_event_count.eq(0)).sum())
    report["exclusion_event_count"] = int(excluded.sum())
    report["execution_seconds"] = time.perf_counter() - started
    (output / "evaluation_report.json").write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    _write_report(output / "B3_REPORT.md", report)
    return report


def _write_report(path: Path, result: dict[str, Any]) -> None:
    lines = ["# B3 Isolation Forest — CERT r4.2", "", "## Methodology and features", "",
             "B3 aggregates logon, device, and file events by user and UTC calendar day. Features are counts only; answer labels and scenario fields are never included in model inputs.", ""]
    lines += [f"- **{name}:** {definition}" for name, definition in FEATURE_DEFINITIONS.items()]
    lines += ["", "After-hours is before 06:00 UTC or at/after 18:00 UTC. At exactly 06:00 the event is in-hours; at exactly 18:00 it is after-hours. A device event is any device.csv row (Connect/Disconnect each count once). A file activity is any file.csv row.", "",
              "## Exclusion policy", "", f"Exact answer-detail `(source, raw_id)` matches are checked against user and timestamp and removed only from training aggregation. {result['training_user_days_with_exclusions_retained']} mixed user-days are retained with features recomputed from eligible rows; {result['fully_excluded_training_user_days_omitted']} fully excluded days are omitted. Validation and test rows are unchanged and scored. No scaler or learned preprocessing statistics are used. Isolation Forest fits training user-day vectors only.", "",
              "## Evaluation", "", "Scores are `-IsolationForest.score_samples`, so larger means more anomalous. Alert budgets measure coverage of exact annotated observable user-days; answer details are not exhaustive negative labels. Precision, recall, specificity, and detection accuracy are not claimed. These results are separate from B1/B2 next-event forecasting metrics.", ""]
    for split in ("validation", "test"):
        d = result["score_distribution"][split]
        lines += [f"### {split.title()}", "", f"User-days scored: {result['n_user_days_scored'][split]:,}. Score min / q25 / median / mean / q75 / max: " + " / ".join(f"{d[k]:.6f}" for k in ("min", "q25", "median", "mean", "q75", "max")) + ".", "", "| Review budget | Alerts | Annotated user-days covered / total | Coverage |", "|---|---:|---:|---:|"]
        for key, budget in result["alert_budgets"][split].items():
            cov = "n/a" if budget["coverage"] is None else f"{budget['coverage']:.3f}"
            lines.append(f"| {key.replace('_', ' ')} | {budget['alerts']} | {budget['annotated_observable_user_days_covered']} / {budget['all_annotated_observable_user_days']} | {cov} |")
        lines += ["", "Top 10 ranked user-days:", "", "| Rank | User | UTC day | Score | Logons | After-hours | PCs | Device | File | Annotated observable |", "|---:|---|---|---:|---:|---:|---:|---:|---:|:---:|"]
        for rank, row in enumerate(result["top_anomalies"][split][:10], 1):
            lines.append(f"| {rank} | {row['entity_id']} | {str(row['day'])[:10]} | {row['anomaly_score']:.6f} | {row[FEATURES[0]]} | {row[FEATURES[1]]} | {row[FEATURES[2]]} | {row[FEATURES[3]]} | {row[FEATURES[4]]} | {'yes' if row['exact_annotated_observable'] else 'no'} |")
        lines.append("")
    lines += ["## Limitations and artifacts", "", "The five features are coarse daily counts and do not encode user baselines, day-of-week, holidays, or other CERT sources. UTC boundaries are used because canonical CERT timestamps are UTC. Contamination is an unsupervised model parameter, not label-tuned. These ranks are triage signals, not findings of insider threat.", "", "Artifacts are in this directory: feature definitions, full and eligible training feature tables, saved joblib model, training configuration, validation/test score and ranked Parquet tables, evaluation JSON, and per-user CSV summaries.", "", "## Test outcomes", ""]
    tests = result.get("test_outcomes")
    if tests:
        lines.extend([f"- **{name}:** {outcome}" for name, outcome in tests.items()])
    else:
        lines.append("Test outcomes are recorded separately from this model run.")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    print(json.dumps(run_b3(), indent=2, default=str))
