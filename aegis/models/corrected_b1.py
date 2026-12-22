"""Exclusion-aware CERT B1 rerun; original B1 modules and artifacts stay untouched."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import time
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from aegis.adapters.cert import CertAdapter, EVENT_COLUMNS
from aegis.models.frequency_models import FrequencyModel
from aegis.models.markov_models import MarkovModel
from aegis.scoring.event_surprise import write_parquet_artifact
from aegis.tokens.split import assign_splits, SplitConfig
from aegis.tokens.tokenizer import BehaviorTokenizer
from aegis.tokens.windows import WindowBatch, make_windows

EXCLUDED_COLUMN = "_excluded_from_fit"
SEGMENT_COLUMN = "_train_segment_id"
EXPECTED_TRAIN_EXCLUSIONS = 919
EXPECTED_TARGET_OBSERVABLES = 2973
EXPECTED_DETAIL_COUNTS = {"train": 919, "validation": 898, "test": 1156}


class ExclusionAwareFrequencyModel(FrequencyModel):
    """Frequency model that omits masked train rows and retains the tokenizer UNK ID."""

    def fit(self, tokens: pd.DataFrame) -> None:
        if EXCLUDED_COLUMN not in tokens:
            raise ValueError(f"Corrected fit requires {EXCLUDED_COLUMN}")
        excluded = tokens[EXCLUDED_COLUMN].astype(bool)
        self.excluded_training_rows = int((tokens["split"].eq("train") & excluded).sum())
        eligible = tokens.loc[~excluded].copy()
        super().fit(eligible)
        self.vocabulary = tuple(sorted(set(self.vocabulary) | {0}))

    def save(self, path: str | Path, dataset: str, model_name: str | None = None) -> Path:
        output = super().save(path, dataset, model_name)
        _add_exclusion_metadata(output, self.excluded_training_rows)
        return output


class ExclusionAwareMarkovModel(MarkovModel):
    """Markov model whose transition contexts are isolated at each excluded row."""

    def fit(self, tokens: pd.DataFrame) -> None:
        required = {EXCLUDED_COLUMN, SEGMENT_COLUMN}
        missing = required - set(tokens.columns)
        if missing:
            raise ValueError(f"Corrected fit requires internal columns: {sorted(missing)}")
        train = tokens.loc[tokens["split"].eq("train")].copy()
        self.excluded_training_rows = int(train[EXCLUDED_COLUMN].astype(bool).sum())
        eligible = train.loc[~train[EXCLUDED_COLUMN].astype(bool)].copy()
        if eligible.empty:
            raise ValueError("No eligible training tokens remain after exclusion")
        self.frequency.fit(eligible)
        self.vocabulary = tuple(sorted(set(self.frequency.vocabulary) | {0}))
        self.frequency.vocabulary = self.vocabulary
        self.transitions.clear()
        self.global_transitions.clear()
        ordered = eligible.sort_values(["entity_id", SEGMENT_COLUMN, "ts"], kind="mergesort")
        for (entity_id, _segment), group in ordered.groupby(["entity_id", SEGMENT_COLUMN], sort=True):
            values = [self._known(int(value)) for value in group["token_id"]]
            for index in range(1, len(values)):
                target = values[index]
                for context_order in range(1, min(self.order, index) + 1):
                    context = tuple(values[index - context_order:index])
                    self.transitions[str(entity_id)][context][target] += 1
                    self.global_transitions[context][target] += 1
        self._fitted = True

    def save(self, path: str | Path, dataset: str) -> Path:
        output = super().save(path, dataset)
        _add_exclusion_metadata(output, self.excluded_training_rows)
        return output


def training_segment_ids(entity_ids: pd.Series, splits: pd.Series, excluded: pd.Series) -> np.ndarray:
    """Assign contiguous eligible train segments; each excluded row creates a break."""
    if not (len(entity_ids) == len(splits) == len(excluded)):
        raise ValueError("entity, split, and exclusion arrays must have equal lengths")
    excluded_values = excluded.astype(bool).to_numpy()
    split_values = splits.astype(str).to_numpy()
    entities = entity_ids.astype(str).to_numpy()
    if np.any(excluded_values & (split_values != "train")):
        raise ValueError("Only training rows may be excluded from fit")
    result = np.zeros(len(entities), dtype=np.int64)
    positions: dict[str, list[int]] = {}
    for index, entity in enumerate(entities):
        positions.setdefault(entity, []).append(index)
    for indexes in positions.values():
        segment = 0
        for index in indexes:
            if split_values[index] != "train":
                result[index] = 0
            elif excluded_values[index]:
                result[index] = -1
                segment += 1
            else:
                result[index] = segment
    return result


def training_exclusion_mask(splits: pd.Series, indexed_observables: pd.Series) -> pd.Series:
    """Mask only indexed-target observable rows whose split is train."""
    if len(splits) != len(indexed_observables):
        raise ValueError("split and observable arrays must have equal lengths")
    return splits.astype(str).eq("train") & indexed_observables.astype(bool)


def make_exclusion_safe_windows(
    tokens: pd.DataFrame, excluded: pd.Series, segment_ids: np.ndarray, window_size: int = 20
) -> WindowBatch:
    """Build train windows separately inside each contiguous eligible segment."""
    if len(tokens) != len(excluded) or len(tokens) != len(segment_ids):
        raise ValueError("token, exclusion, and segment arrays must have equal lengths")
    frame = tokens.copy()
    frame[EXCLUDED_COLUMN] = excluded.astype(bool).to_numpy()
    frame[SEGMENT_COLUMN] = segment_ids
    frame = frame.loc[frame["split"].eq("train") & ~frame[EXCLUDED_COLUMN]]
    batches: list[WindowBatch] = []
    for (_entity, _segment), group in frame.groupby(["entity_id", SEGMENT_COLUMN], sort=True):
        window_tokens = group[["ts", "entity_id", "token_id"]].copy()
        window_tokens["split"] = "train"
        batches.append(make_windows(window_tokens, window_size=window_size))
    if not batches:
        return WindowBatch(
            np.empty((0, window_size), dtype=np.int64), np.asarray([], dtype=np.int64),
            np.asarray([], dtype=str), np.asarray([], dtype="datetime64[ns]"), np.asarray([], dtype=str)
        )
    nonempty = [batch for batch in batches if len(batch.targets)]
    if not nonempty:
        return WindowBatch(
            np.empty((0, window_size), dtype=np.int64), np.asarray([], dtype=np.int64),
            np.asarray([], dtype=str), np.asarray([], dtype="datetime64[ns]"), np.asarray([], dtype=str)
        )
    return WindowBatch(
        inputs=np.concatenate([batch.inputs for batch in nonempty]),
        targets=np.concatenate([batch.targets for batch in nonempty]),
        entity_ids=np.concatenate([batch.entity_ids for batch in nonempty]),
        target_ts=np.concatenate([batch.target_ts for batch in nonempty]),
        splits=np.concatenate([batch.splits for batch in nonempty]),
    )


def run_corrected_b1(
    output_dir: str | Path = "artifacts/results/b1_cert_corrected",
    original_results_path: str | Path = "artifacts/results/b1_cert/results.json",
    raw_root: str | Path = "data/raw/cert_r4.2",
    answers_root: str | Path = "data/raw/cert_answers",
) -> dict[str, Any]:
    """Run corrected B1 into a new directory, aborting if audit counts differ."""
    started = time.perf_counter()
    output = Path(output_dir)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite corrected output directory: {output}")
    original_path = Path(original_results_path)
    original = json.loads(original_path.read_text(encoding="utf-8"))
    if original.get("dataset") != "CERT r4.2":
        raise ValueError("Original B1 results do not identify CERT r4.2")
    original_hashes_before = _original_manifest(original_path)

    adapter = CertAdapter(raw_root=raw_root, answers_root=answers_root)
    labels = adapter.load_labels()
    users = adapter._select_users(labels)
    kinds = ("logon", "device", "file")
    frames = [adapter._read_event_file(kind, users) for kind in kinds]
    frames = [frame for frame in frames if not frame.empty]
    if not frames:
        raise ValueError("CERT adapter returned no selected source events")
    events_with_ids = pd.concat(frames, ignore_index=True)
    events_with_ids = events_with_ids.sort_values(["ts", "entity_id", "source"], kind="mergesort").reset_index(drop=True)
    if events_with_ids.duplicated(["source", "_raw_id"]).any():
        raise ValueError("Duplicate (source,id) rows found in selected CERT input")
    if not set(EVENT_COLUMNS).issubset(events_with_ids.columns):
        raise ValueError("Adapter event schema mismatch")

    target_details, detail_rows, non_target_detail_rows = _target_detail_pairs(answers_root)
    target_pairs = set(target_details)
    if len(target_pairs) != EXPECTED_TARGET_OBSERVABLES:
        raise ValueError(f"Expected {EXPECTED_TARGET_OBSERVABLES} indexed-target observables; found {len(target_pairs)}")
    event_lookup = {
        (str(source).lower(), str(raw_id)): (str(entity), pd.Timestamp(ts))
        for source, raw_id, entity, ts in events_with_ids[["source", "_raw_id", "entity_id", "ts"]].itertuples(index=False, name=None)
    }
    missing_pairs = target_pairs - set(event_lookup)
    if missing_pairs:
        raise ValueError(f"Answer detail IDs not found in selected raw event rows: {len(missing_pairs)}")
    mismatched_details = [pair for pair, expected in target_details.items() if event_lookup[pair] != expected]
    if mismatched_details:
        raise ValueError(f"Answer detail source/ID user or timestamp mismatch: {len(mismatched_details)}")

    boundaries = original["split_boundaries"]
    split_config = SplitConfig(
        pd.Timestamp(boundaries["train_end_inclusive"]),
        pd.Timestamp(boundaries["validation_end_inclusive"]),
    )
    split_events = assign_splits(events_with_ids, split_config)
    event_pairs = list(zip(split_events["source"].astype(str).str.lower(), split_events["_raw_id"].astype(str), strict=True))
    observable = pd.Series([pair in target_pairs for pair in event_pairs], index=split_events.index, dtype=bool)
    excluded = training_exclusion_mask(split_events["split"], observable)
    detail_counts = Counter()
    for row, pair in zip(split_events.itertuples(index=False), event_pairs, strict=True):
        if pair in target_pairs:
            detail_counts[str(row.split)] += 1
    observed_counts = {split: int(detail_counts[split]) for split in ("train", "validation", "test")}
    if observed_counts != EXPECTED_DETAIL_COUNTS:
        raise ValueError(f"Indexed-target observable counts differ from audit: {observed_counts}; expected {EXPECTED_DETAIL_COUNTS}")
    excluded_count = int(excluded.sum())
    if excluded_count != EXPECTED_TRAIN_EXCLUSIONS:
        raise ValueError(f"Expected {EXPECTED_TRAIN_EXCLUSIONS} exact training exclusions; found {excluded_count}")
    if int((observable & split_events["split"].ne("train")).sum()) != EXPECTED_DETAIL_COUNTS["validation"] + EXPECTED_DETAIL_COUNTS["test"]:
        raise ValueError("Validation/test answer-detail observables changed unexpectedly")

    # Tokenizer vocabulary and statistics use eligible train rows only. All events remain
    # in the transformed token table, preserving validation/test event coverage.
    eligible_fit_events = split_events.loc[~excluded, EVENT_COLUMNS + ["split"]]
    tokenizer = BehaviorTokenizer(max_vocab=256)
    tokenizer.fit(eligible_fit_events)
    transform_input = split_events[EVENT_COLUMNS + ["split"]]
    tokens = tokenizer.transform(transform_input)
    ordered_events = split_events.sort_values(["entity_id", "ts"], kind="mergesort").reset_index(drop=True)
    if not (tokens["entity_id"].astype(str).to_numpy() == ordered_events["entity_id"].astype(str).to_numpy()).all() or not (pd.to_datetime(tokens["ts"], utc=True).to_numpy() == pd.to_datetime(ordered_events["ts"], utc=True).to_numpy()).all():
        raise AssertionError("Token rows do not align with the separate raw-ID sidecar")
    ordered_pairs = list(zip(ordered_events["source"].astype(str).str.lower(), ordered_events["_raw_id"].astype(str), strict=True))
    ordered_observable = np.asarray([pair in target_pairs for pair in ordered_pairs], dtype=bool)
    ordered_split = ordered_events["split"].astype(str).to_numpy()
    excluded_ordered = ordered_observable & (ordered_split == "train")
    segments = training_segment_ids(tokens["entity_id"], tokens["split"], pd.Series(excluded_ordered))
    train_tokens = tokens.copy()
    train_tokens[EXCLUDED_COLUMN] = excluded_ordered
    train_tokens[SEGMENT_COLUMN] = segments
    windows = make_exclusion_safe_windows(tokens, pd.Series(excluded_ordered), segments, window_size=20)
    if len(windows.targets) and any(windows.splits != "train"):
        raise AssertionError("Corrected training windows include a non-training target")

    model_classes = {
        "global_frequency": lambda: ExclusionAwareFrequencyModel(smoothing=0.1, per_entity=False),
        "per_entity_frequency": lambda: ExclusionAwareFrequencyModel(smoothing=0.1, per_entity=True),
        "markov_order_1": lambda: ExclusionAwareMarkovModel(order=1, smoothing=0.1),
        "markov_order_2": lambda: ExclusionAwareMarkovModel(order=2, smoothing=0.1),
    }
    output.mkdir(parents=True)
    mask = pd.DataFrame({
        "row_index": np.arange(len(tokens), dtype=np.int64),
        "ts": tokens["ts"], "entity_id": tokens["entity_id"],
        "source": ordered_events["source"].astype(str), "raw_id": ordered_events["_raw_id"].astype(str),
        "split": tokens["split"], "indexed_target_observable": ordered_observable,
        "excluded_from_fit": excluded_ordered, "train_segment_id": segments,
    })
    _write_dataset_parquet(tokens, output / "tokens.parquet")
    _write_dataset_parquet(mask, output / "exclusion_mask.parquet")

    train_strings = tokens.loc[tokens.split.eq("train"), ["token_id", "token_str"]].drop_duplicates("token_id")
    token_strings = {int(token_id): str(token_str) for token_id, token_str in train_strings.itertuples(index=False, name=None)}
    token_strings.setdefault(0, "<UNK>")
    all_metrics: dict[str, Any] = {}
    per_user: list[dict[str, Any]] = []
    for name, factory in model_classes.items():
        model = factory()
        model.fit(train_tokens)
        model.save(output / "models" / f"{name}.json", dataset="CERT r4.2")
        all_metrics[name] = {}
        for split in ("validation", "test"):
            score_frame, forecast_frame, metrics, user_rows = _score_split(model, tokens, token_strings, split)
            write_parquet_artifact(score_frame, output / name / split / "scores_event.parquet", "CERT r4.2")
            write_parquet_artifact(forecast_frame, output / name / split / "forecasts.parquet", "CERT r4.2")
            all_metrics[name][split] = metrics
            per_user.extend({"model": name, "split": split, **row} for row in user_rows)
    pd.DataFrame(per_user).to_csv(output / "per_user_metrics.csv", index=False)

    original_hashes_after = _original_manifest(original_path)
    if original_hashes_after != original_hashes_before:
        raise RuntimeError("Original B1 source/artifact manifest changed during corrected run")
    original_hashes = original_hashes_before
    original_metrics = original["forecast_metrics"]
    result = {
        "dataset": "CERT r4.2", "status": "completed", "exclusion_policy": "Exact answer-detail source/raw-ID pairs for indexed target users, train split only",
        "expected_train_observables": EXPECTED_TRAIN_EXCLUSIONS, "excluded_train_observables": excluded_count,
        "indexed_target_detail_counts_by_split": observed_counts, "non_target_detail_rows_not_excluded": non_target_detail_rows,
        "split_boundaries": boundaries, "split_rows": tokens.split.value_counts().sort_index().to_dict(),
        "training_rows_before_exclusion": int(tokens.split.eq("train").sum()),
        "training_rows_after_exclusion": int(tokens.split.eq("train").sum() - excluded_count),
        "validation_test_rows_preserved": {split: int(tokens.split.eq(split).sum()) for split in ("validation", "test")},
        "training_token_vocab_size": len(tokenizer.token_to_id), "train_observed_token_ids": int(tokens.loc[tokens.split.eq("train") & ~pd.Series(excluded_ordered), "token_id"].nunique()),
        "training_windows": {"window_size": 20, "count": len(windows.targets), "counts_by_split": pd.Series(windows.splits).value_counts().to_dict()},
        "metrics": all_metrics, "original_metrics": original_metrics,
        "artifacts": {"tokens": str(output / "tokens.parquet"), "exclusion_mask": str(output / "exclusion_mask.parquet"), "models": {name: str(output / "models" / f"{name}.json") for name in model_classes}, "per_user_metrics": str(output / "per_user_metrics.csv")},
        "original_artifact_sha256": original_hashes,
        "annotation_features": False,
    }
    result["execution_seconds"] = time.perf_counter() - started
    (output / "results.json").write_text(json.dumps(result, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    _write_corrected_report(output / "B1_CORRECTED_REPORT.md", result)
    return result


def _target_detail_pairs(answers_root: str | Path) -> tuple[dict[tuple[str, str], tuple[str, pd.Timestamp]], int, dict[str, int]]:
    root = Path(answers_root) / "answers"
    index_path = root / "insiders.csv"
    if not index_path.is_file():
        raise FileNotFoundError(f"Missing filtered r4.2 answer index: {index_path}")
    index = pd.read_csv(index_path, dtype=str).fillna("")
    required = {"dataset", "scenario", "details", "user"}
    if not required.issubset(index.columns) or set(index["dataset"].str.strip()) != {"4.2"}:
        raise ValueError("Answer index is not the verified dataset=4.2 mapping")
    target_details: dict[tuple[str, str], tuple[str, pd.Timestamp]] = {}
    detail_rows = 0
    other_user_rows: Counter[str] = Counter()
    for row in index.to_dict("records"):
        detail = root / f"r4.2-{row['scenario'].strip()}" / PurePosixPath(row["details"]).name
        if not detail.is_file():
            raise FileNotFoundError(f"Missing r4.2 detail file: {detail}")
        with detail.open("r", encoding="utf-8-sig", newline="") as stream:
            for fields in csv.reader(stream):
                if len(fields) < 4 or fields[0].strip().lower() not in {"logon", "device", "file"}:
                    continue
                detail_rows += 1
                source, raw_id, user = fields[0].strip().lower(), fields[1].strip(), fields[3].strip()
                if user == row["user"].strip():
                    timestamp = pd.to_datetime(fields[2].strip(), format="%m/%d/%Y %H:%M:%S", utc=True)
                    pair = (source, raw_id)
                    detail_value = (user, timestamp)
                    if pair in target_details and target_details[pair] != detail_value:
                        raise ValueError(f"Conflicting answer detail records for {pair}")
                    target_details[pair] = detail_value
                else:
                    other_user_rows[source] += 1
    return target_details, detail_rows, dict(other_user_rows)


def _score_split(model: Any, tokens: pd.DataFrame, token_strings: dict[int, str], split: str) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], list[dict[str, Any]]]:
    frame = tokens.loc[tokens["split"].eq(split)].sort_values(["entity_id", "ts"], kind="mergesort")
    scores: list[dict[str, Any]] = []
    forecasts: list[dict[str, Any]] = []
    user_rows = []
    hit1 = hit3 = 0
    losses: list[float] = []
    fallback = Counter()
    for entity, group in frame.groupby("entity_id", sort=True):
        history: list[int] = []
        u_hit1 = u_hit3 = 0
        u_losses: list[float] = []
        for row in group.to_dict("records"):
            if isinstance(model, ExclusionAwareFrequencyModel) and not model.per_entity:
                distribution = model.predict_next(history)
            else:
                distribution = model.predict_next_for_entity(history, str(entity))
            ranked = sorted(distribution.items(), key=lambda item: (-item[1], item[0]))[:3]
            actual = int(row["token_id"])
            probability = float(distribution.get(actual, 0.0))
            loss = -math.log(max(probability, 1e-300))
            correct1 = bool(ranked and ranked[0][0] == actual)
            correct3 = any(token_id == actual for token_id, _ in ranked)
            hit1 += correct1; hit3 += correct3; losses.append(loss)
            u_hit1 += correct1; u_hit3 += correct3; u_losses.append(loss)
            scores.append({"ts": row["ts"], "entity_id": str(entity), "token_id": actual, "p_actual": probability, "surprise": loss})
            for rank, (token_id, prob) in enumerate(ranked, 1):
                forecasts.append({"entity_id": str(entity), "ts": row["ts"], "rank": rank, "token_str": token_strings.get(int(token_id), "<UNK>"), "prob": float(prob)})
            if isinstance(model, ExclusionAwareMarkovModel):
                context = model._context(history)
                counts = model.transitions.get(str(entity), {}).get(context)
                if counts:
                    fallback[f"order{model.order}"] += 1
                elif model.order == 2 and history and model.transitions.get(str(entity), {}).get((model._known(history[-1]),)):
                    fallback["order1"] += 1
                else:
                    fallback["frequency"] += 1
            history.append(actual)
        n = len(group)
        user_rows.append({"entity_id": str(entity), "n": n, "top1_accuracy": u_hit1 / n, "top3_accuracy": u_hit3 / n, "nll": float(np.mean(u_losses))})
    n = len(scores)
    metrics = {"n": n, "users": len(user_rows), "top1_accuracy": hit1 / n, "top3_accuracy": hit3 / n, "nll": float(np.mean(losses)), "fallback_counts": dict(fallback)}
    return (
        pd.DataFrame(scores, columns=["ts", "entity_id", "token_id", "p_actual", "surprise"]),
        pd.DataFrame(forecasts, columns=["entity_id", "ts", "rank", "token_str", "prob"]),
        metrics, user_rows,
    )


def _write_dataset_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(frame, preserve_index=False)
    metadata = dict(table.schema.metadata or {})
    metadata[b"dataset"] = b"CERT r4.2"
    pq.write_table(table.replace_schema_metadata(metadata), path)


def _add_exclusion_metadata(path: Path, excluded_rows: int) -> None:
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["training_exclusion"] = {
        "excluded_indexed_target_observables": int(excluded_rows),
        "policy": "exact source/raw ID matches in train only",
        "sequence_breaks_at_excluded_rows": True,
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _original_manifest(original_results_path: Path) -> dict[str, str]:
    root = original_results_path.parent
    paths = [root / "results.json", root / "report.md", root / "B1_FINAL_AUDIT.md", root / "run_metadata.json", root / "tokens.parquet", root / "per_user_metrics.csv"]
    paths += list((root / "models").glob("*.json")) if (root / "models").exists() else []
    for model in ("global_frequency", "per_entity_frequency", "markov_order_1", "markov_order_2"):
        paths += list((root / model).rglob("*.parquet")) if (root / model).exists() else []
    sources = [Path("aegis/models/frequency_models.py"), Path("aegis/models/markov_models.py"), Path("aegis/models/run_b1.py"), Path("aegis/scoring/event_surprise.py")]
    result = {}
    for path in paths + sources:
        if path.is_file():
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            result[str(path)] = digest.hexdigest()
    return result


def _write_corrected_report(path: Path, result: dict[str, Any]) -> None:
    original, corrected = result["original_metrics"], result["metrics"]
    names = ("global_frequency", "per_entity_frequency", "markov_order_1", "markov_order_2")
    lines = [
        "# Corrected B1 — CERT r4.2",
        "",
        "The corrected run excludes exact indexed-target answer-detail source/raw-ID observables from training. Validation and test rows remain in evaluation. Original artifacts under `artifacts/results/b1_cert/` were not overwritten.",
        "",
        f"Exact train exclusions: **{result['excluded_train_observables']} / {result['expected_train_observables']}**. Training rows after exclusion: {result['training_rows_after_exclusion']:,} of {result['training_rows_before_exclusion']:,}.",
        "",
        "## Validation comparison",
        "",
        "| Model | Original Top-1 | Corrected Top-1 | Original Top-3 | Corrected Top-3 | Original NLL | Corrected NLL |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in names:
        before, after = original[name]["validation"], corrected[name]["validation"]
        lines.append(f"| {name} | {before['top1_accuracy']:.4f} | {after['top1_accuracy']:.4f} | {before['top3_accuracy']:.4f} | {after['top3_accuracy']:.4f} | {before['nll']:.4f} | {after['nll']:.4f} |")
    lines += ["", "## Test comparison", "", "| Model | Original Top-1 | Corrected Top-1 | Original Top-3 | Corrected Top-3 | Original NLL | Corrected NLL |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name in names:
        before, after = original[name]["test"], corrected[name]["test"]
        lines.append(f"| {name} | {before['top1_accuracy']:.4f} | {after['top1_accuracy']:.4f} | {before['top3_accuracy']:.4f} | {after['top3_accuracy']:.4f} | {before['nll']:.4f} | {after['nll']:.4f} |")
    lines += [
        "",
        "## Exclusion and sequence handling",
        "",
        "Only exact `(source, raw ID)` observables whose detail-record user matches the answer-index target user were excluded, and only when their timestamp falls in training. All validation/test observables remain present. The canonical event and token schemas are unchanged; raw IDs and exclusion flags are in `exclusion_mask.parquet`.",
        "",
        "Each excluded training position ends one eligible sequence segment and begins a break before the next eligible position. Frequency counts omit the row. Markov transitions and training windows are built inside each contiguous eligible segment, so none bridge an excluded event.",
        "",
        "Forecast metrics use the original chronological boundaries and next-token calculation. Answer annotations are not model features. This is forecast comparison, not anomaly-detection performance.",
        "",
        "## Artifacts",
        "",
        "All corrected outputs, including per-model validation/test scores and forecasts, model JSON, the exclusion sidecar, per-user metrics, and `results.json`, are in `artifacts/results/b1_cert_corrected/`.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
