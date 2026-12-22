"""Assemble existing B1–B4 held-out outputs into contract tables."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from aegis.adapters.cert import CertAdapter
from aegis.evidence import BehavioralEvidenceBuilder
from aegis.models.corrected_b1 import EXPECTED_TRAIN_EXCLUSIONS
from aegis.scoring.event_surprise import write_parquet_artifact
from aegis.scoring.risk_combiner import RISK_COMBINERS

DATASET = "CERT r4.2"
ROOT = Path("artifacts/results")
OUTPUT = ROOT / "integration_i1"


def run_integration(output_dir: str | Path = OUTPUT, overwrite: bool = False) -> dict[str, Any]:
    output = Path(output_dir)
    if output.exists() and any(output.iterdir()) and not overwrite:
        raise FileExistsError(f"Refusing to overwrite non-empty integration output: {output}")
    b1, b2, b3, b4 = (ROOT / name for name in ("b1_cert_corrected", "b2_gru", "b3_isolation_forest", "b4_temporal_graph_integration"))
    for required in (b1 / "results.json", b1 / "tokens.parquet", b1 / "exclusion_mask.parquet",
                     b2 / "results.json", b2 / "test" / "scores_event.parquet", b3 / "evaluation_report.json",
                     b4 / "evaluation_report.json"):
        if not required.is_file():
            raise FileNotFoundError(f"Required trained artifact is missing: {required}")
    b1_report = json.loads((b1 / "results.json").read_text(encoding="utf-8"))
    b2_report = json.loads((b2 / "results.json").read_text(encoding="utf-8"))
    if b1_report.get("dataset") != DATASET or b2_report.get("dataset") != DATASET:
        raise ValueError("B1/B2 dataset markers do not identify CERT r4.2")
    if int(b1_report.get("excluded_train_observables", -1)) != EXPECTED_TRAIN_EXCLUSIONS:
        raise ValueError("Corrected B1 does not record the exact 919 training-event exclusions")
    boundaries = b1_report["split_boundaries"]
    for path in (b3 / "training_config.json", b4 / "training_config.json"):
        config = json.loads(path.read_text(encoding="utf-8"))
        if config.get("split_boundaries") != boundaries or int(config.get("exact_excluded_training_events", 919)) != 919:
            raise ValueError(f"Split boundaries or exclusions differ in {path}")

    tokens = pd.read_parquet(b1 / "tokens.parquet")
    scores_event = pd.concat([pd.read_parquet(b2 / split / "scores_event.parquet").assign(split=split)
                              for split in ("validation", "test")], ignore_index=True)
    forecasts = pd.concat([pd.read_parquet(b2 / split / "forecasts.parquet").assign(split=split)
                           for split in ("validation", "test")], ignore_index=True)
    scores_event["ts"] = pd.to_datetime(scores_event.ts, utc=True)
    forecasts["ts"] = pd.to_datetime(forecasts.ts, utc=True)
    key = ["entity_id", "ts"]
    token_keys = tokens.loc[tokens.split.isin(["validation", "test"]), key + ["token_id", "split"]].copy()
    token_keys["ts"] = pd.to_datetime(token_keys.ts, utc=True)
    token_counter = lambda frame: Counter((str(row.entity_id), pd.Timestamp(row.ts), int(row.token_id)) for row in frame.itertuples())
    if token_counter(token_keys) != token_counter(scores_event):
        raise ValueError("B2 event scores do not align one-to-one with corrected B1 held-out tokens")
    if forecasts.duplicated(key + ["rank"]).any():
        forecasts = forecasts.groupby(key + ["token_str"], as_index=False).prob.mean()
        forecasts = forecasts.sort_values(key + ["prob", "token_str"], ascending=[True, True, False, True], kind="mergesort")
        forecasts["rank"] = forecasts.groupby(key).cumcount() + 1
        forecasts = forecasts.loc[forecasts["rank"].le(3)]
    if "split" in forecasts:
        forecasts = forecasts.drop(columns="split")

    seq = scores_event.assign(day=scores_event.ts.dt.floor("D")).groupby(["entity_id", "day", "split"], as_index=False).agg(seq_score=("surprise", "mean"))
    if_rows = []
    for split in ("validation", "test"):
        path = b4 / "b3_plus_graph" / f"{split}_anomaly_scores.parquet"
        if not path.is_file():
            raise FileNotFoundError(f"Required B4 combined-model scores are missing: {path}")
        frame = pd.read_parquet(path)
        if "dataset" in frame and not frame.dataset.eq(DATASET).all():
            raise ValueError(f"Unexpected dataset values in {path}")
        if not frame.split.eq(split).all():
            raise ValueError(f"Unexpected split rows in {path}")
        if "exact_annotated_observable" in frame:
            frame = frame.drop(columns="exact_annotated_observable")
        if_rows.append(frame[["entity_id", "day", "split", "anomaly_score"]].rename(columns={"anomaly_score": "if_score"}))
    if_day = pd.concat(if_rows, ignore_index=True)
    if_day["day"] = pd.to_datetime(if_day.day, utc=True).dt.floor("D")
    seq["day"] = pd.to_datetime(seq.day, utc=True)
    day = if_day.merge(seq, on=["entity_id", "day", "split"], how="inner", validate="one_to_one")
    if day.empty:
        raise ValueError("GRU and B4 have no aligned held-out user-days")
    day["seq_score"] = day.groupby("split", group_keys=False).seq_score.rank(pct=True, method="average")
    day["if_score"] = day.groupby("split", group_keys=False).if_score.rank(pct=True, method="average")
    combiner = RISK_COMBINERS.get("mean_normalized")()
    day["risk"] = [combiner.combine(a, b) for a, b in zip(day.seq_score, day.if_score, strict=True)]
    day["top_reason"] = np.where(day.seq_score >= day.if_score, "Higher relative GRU event surprise", "Higher relative B3-plus-graph anomaly score")
    day = day.sort_values(["day", "risk", "entity_id"], ascending=[True, False, True], kind="mergesort")
    day["rank"] = day.groupby("day").cumcount() + 1
    canonical_day = day[["entity_id", "day", "seq_score", "if_score", "risk", "rank", "top_reason"]].copy()
    canonical_scores = scores_event[["ts", "entity_id", "token_id", "p_actual", "surprise"]].copy()

    adapter = CertAdapter()
    labels = adapter.load_labels()
    users = adapter._select_users(labels)
    source_frames = [adapter._read_event_file(source, users) for source in ("logon", "device", "file")]
    events = pd.concat([frame for frame in source_frames if not frame.empty], ignore_index=True)
    events = events.sort_values(["ts", "entity_id", "source"], kind="mergesort").reset_index(drop=True)
    if set(events.source.dropna().astype(str)) - {"logon", "device", "file"}:
        raise ValueError("CERT integrated events contain unsupported source types")
    if labels.empty:
        raise ValueError("CERT labels unavailable: raw answer key is required to preserve canonical labels")

    output.mkdir(parents=True, exist_ok=True)
    write_parquet_artifact(events[["ts", "entity_id", "source", "host", "activity", "attrs", "dataset"]], output / "events.parquet", DATASET)
    write_parquet_artifact(labels[["entity_id", "start", "end", "scenario", "stealth"]], output / "labels.parquet", DATASET)
    write_parquet_artifact(tokens[["ts", "entity_id", "token_id", "token_str", "gap_seconds", "split"]], output / "tokens.parquet", DATASET)
    write_parquet_artifact(canonical_scores, output / "scores_event.parquet", DATASET)
    write_parquet_artifact(canonical_day, output / "scores_day.parquet", DATASET)
    write_parquet_artifact(forecasts[["entity_id", "ts", "rank", "token_str", "prob"]], output / "forecasts.parquet", DATASET)
    summary = {
        "dataset": DATASET, "status": "completed", "pipeline": "CERT r4.2 corrected B1 tokens + B2 GRU + B3-plus-graph B4 anomaly scores",
        "risk_semantics": "Mean of within-split percentile ranks for mean daily GRU surprise and B3-plus-graph anomaly score; behavioural triage only, not probability of wrongdoing.",
        "source_types": ["logon", "device", "file"], "http_available": False, "email_available": False,
        "excluded_training_events": EXPECTED_TRAIN_EXCLUSIONS, "split_boundaries": boundaries,
        "risk_combiner": "mean_normalized", "score_normalization": "Empirical percentile rank independently within validation and test split.",
        "b2_gru_test": b2_report.get("metrics", {}).get("test"),
        "artifact_rows": {"events": len(events), "labels": len(labels), "tokens": len(tokens), "scores_event": len(canonical_scores), "scores_day": len(canonical_day), "forecasts": len(forecasts)},
        "b4_comparison_reference": "See b4_temporal_graph_integration/evaluation_report.json; this integration uses B3-plus-graph for if_score and does not claim consistent improvement over B3.",
        "files": ["events.parquet", "labels.parquet", "tokens.parquet", "scores_event.parquet", "scores_day.parquet", "forecasts.parquet", "evidence_examples.json"],
    }
    evidence_builder = BehavioralEvidenceBuilder(last_n=10)
    evidence_rows = day.loc[day.split.eq("test")].nlargest(10, "risk", keep="first")
    evidence = [evidence_builder.build(
        str(row.entity_id),
        {"events": events, "scores_day": canonical_day, "scores_event": canonical_scores,
         "tokens": tokens, "day": row.day, "results": summary},
        forecasts,
    ) for row in evidence_rows.itertuples()]
    evidence_path = output / "evidence_examples.json"
    evidence_path.write_text(json.dumps({"dataset": DATASET, "evidence": evidence}, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    summary["evidence_example_count"] = len(evidence)
    (output / "results.json").write_text(json.dumps(summary, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    for name in ("events", "labels", "tokens", "scores_event", "scores_day", "forecasts"):
        schema = pq.read_schema(output / f"{name}.parquet")
        if (schema.metadata or {}).get(b"dataset") != DATASET.encode():
            raise ValueError(f"Dataset marker missing after writing {name}")
    return summary


if __name__ == "__main__":
    print(json.dumps(run_integration(), indent=2, default=str))
