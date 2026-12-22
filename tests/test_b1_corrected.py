"""Unit and local-CERT integration tests for the exclusion-aware B1 rerun."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from aegis.models.corrected_b1 import (
    EXCLUDED_COLUMN,
    SEGMENT_COLUMN,
    ExclusionAwareFrequencyModel,
    ExclusionAwareMarkovModel,
    _score_split,
    _target_detail_pairs,
    _original_manifest,
    make_exclusion_safe_windows,
    training_exclusion_mask,
    training_segment_ids,
)


def _small_tokens() -> pd.DataFrame:
    return pd.DataFrame({
        "ts": pd.date_range("2025-01-01", periods=4, freq="h", tz="UTC"),
        "entity_id": ["u1"] * 4,
        "token_id": [1, 2, 3, 4],
        "token_str": ["a", "b", "c", "d"],
        "gap_seconds": [0.0, 3600.0, 3600.0, 3600.0],
        "split": ["train"] * 4,
    })


def test_training_mask_excludes_only_train_observables() -> None:
    splits = pd.Series(["train", "train", "validation", "test"])
    observables = pd.Series([True, False, True, True])
    mask = training_exclusion_mask(splits, observables)
    assert mask.tolist() == [True, False, False, False]
    with pytest.raises(ValueError, match="equal lengths"):
        training_exclusion_mask(splits, observables.iloc[:2])


def test_excluded_positions_break_markov_transitions_and_training_windows() -> None:
    tokens = _small_tokens()
    excluded = pd.Series([False, True, False, False])
    segments = training_segment_ids(tokens.entity_id, tokens.split, excluded)
    assert segments.tolist() == [0, -1, 1, 1]
    fit_tokens = tokens.copy()
    fit_tokens[EXCLUDED_COLUMN] = excluded
    fit_tokens[SEGMENT_COLUMN] = segments

    frequency = ExclusionAwareFrequencyModel(smoothing=0.1)
    frequency.fit(fit_tokens)
    assert frequency.excluded_training_rows == 1
    assert sum(frequency.global_counts.values()) == 3
    assert 2 not in frequency.global_counts

    for order in (1, 2):
        model = ExclusionAwareMarkovModel(order=order, smoothing=0.1)
        model.fit(fit_tokens)
        assert model.excluded_training_rows == 1
        assert not model.transitions["u1"].get((1,), {}).get(3)
        assert model.transitions["u1"][(3,)][4] == 1
        windows = make_exclusion_safe_windows(tokens, excluded, segments, window_size=1)
        assert windows.inputs.tolist() == [[3]]
        assert windows.targets.tolist() == [4]
        assert windows.splits.tolist() == ["train"]


def test_excluded_ids_are_not_counted_and_unknown_has_reserved_support() -> None:
    tokens = _small_tokens()
    tokens[EXCLUDED_COLUMN] = [False, True, False, False]
    tokens[SEGMENT_COLUMN] = [0, -1, 1, 1]
    model = ExclusionAwareFrequencyModel(smoothing=0.5, per_entity=True)
    model.fit(tokens)
    assert model.global_counts == Counter({1: 1, 3: 1, 4: 1})
    assert 2 not in model.entity_counts["u1"]
    distribution = model.predict_next_for_entity([], "u1")
    assert 0 in distribution
    assert sum(distribution.values()) == pytest.approx(1.0)


def test_validation_and_test_rows_are_not_masked() -> None:
    splits = pd.Series(["train", "train", "validation", "test"])
    obs = pd.Series([False, True, True, True])
    mask = training_exclusion_mask(splits, obs)
    assert mask.tolist() == [False, True, False, False]
    segments = training_segment_ids(pd.Series(["u", "u", "u", "u"]), splits, mask)
    assert segments.tolist() == [0, -1, 0, 0]


def test_corrected_metric_function_uses_actual_next_token_and_nll() -> None:
    train = pd.DataFrame({
        "ts": pd.date_range("2025-01-01", periods=4, freq="h", tz="UTC"),
        "entity_id": ["u"] * 4, "token_id": [1, 2, 1, 2],
        "token_str": ["a", "b", "a", "b"], "gap_seconds": [0.0] * 4,
        "split": ["train"] * 4,
    })
    heldout = pd.DataFrame({
        "ts": pd.date_range("2025-01-02", periods=2, freq="h", tz="UTC"),
        "entity_id": ["u"] * 2, "token_id": [1, 2], "token_str": ["a", "b"],
        "gap_seconds": [0.0] * 2, "split": ["test"] * 2,
    })
    tokens = pd.concat([train, heldout], ignore_index=True)
    tokens[EXCLUDED_COLUMN] = False
    tokens[SEGMENT_COLUMN] = 0
    model = ExclusionAwareMarkovModel(order=1, smoothing=0.1)
    model.fit(tokens)
    scores, forecasts, metrics, _ = _score_split(model, tokens, {0: "<UNK>", 1: "a", 2: "b"}, "test")
    assert list(scores.token_id) == [1, 2]
    assert scores.surprise.tolist() == pytest.approx((-np.log(scores.p_actual)).tolist())
    assert len(forecasts) == 6
    assert metrics["n"] == 2
    assert metrics["top1_accuracy"] == pytest.approx(1.0)


RAW_FILES = [Path("data/raw/cert_r4.2") / name for name in ("logon.csv", "device.csv", "file.csv")]
CORRECTED_ROOT = Path("artifacts/results/b1_cert_corrected")
HAS_LOCAL_CERT = all(path.is_file() for path in RAW_FILES) and Path("data/raw/cert_answers/answers/insiders.csv").is_file()


@pytest.mark.skipif(not HAS_LOCAL_CERT, reason="local CERT r4.2 raw data is unavailable")
def test_cert_answer_details_reproduce_exact_919_training_observables() -> None:
    from aegis.models.corrected_b1 import EXPECTED_TRAIN_EXCLUSIONS, EXPECTED_DETAIL_COUNTS

    records, _, _ = _target_detail_pairs("data/raw/cert_answers")
    assert len(records) == 2973
    original = json.loads(Path("artifacts/results/b1_cert/results.json").read_text(encoding="utf-8"))
    train_end = pd.Timestamp(original["split_boundaries"]["train_end_inclusive"])
    val_end = pd.Timestamp(original["split_boundaries"]["validation_end_inclusive"])
    counts = Counter()
    for _pair, (_user, timestamp) in records.items():
        split = "train" if timestamp <= train_end else ("validation" if timestamp <= val_end else "test")
        counts[split] += 1
    assert {split: counts[split] for split in ("train", "validation", "test")} == EXPECTED_DETAIL_COUNTS
    assert counts["train"] == EXPECTED_TRAIN_EXCLUSIONS


@pytest.mark.skipif(not HAS_LOCAL_CERT, reason="local CERT r4.2 raw data is unavailable")
@pytest.mark.skipif(not CORRECTED_ROOT.joinpath("results.json").is_file(), reason="corrected B1 run has not been created yet")
def test_corrected_cert_artifacts_exclude_919_preserve_heldout_and_reproduce_metrics() -> None:
    root = CORRECTED_ROOT
    result = json.loads((root / "results.json").read_text(encoding="utf-8"))
    mask = pd.read_parquet(root / "exclusion_mask.parquet")
    original_tokens = pd.read_parquet("artifacts/results/b1_cert/tokens.parquet")
    corrected_tokens = pd.read_parquet(root / "tokens.parquet")
    assert int(mask.excluded_from_fit.sum()) == 919
    assert int(mask.loc[mask.split.eq("train"), "excluded_from_fit"].sum()) == 919
    assert not mask.loc[mask.split.ne("train"), "excluded_from_fit"].any()
    for column in ("entity_id", "ts", "split"):
        assert original_tokens[column].tolist() == corrected_tokens[column].tolist()
    assert result["validation_test_rows_preserved"] == {"validation": 25081, "test": 25082}
    eligible = corrected_tokens.loc[corrected_tokens.split.eq("train") & ~mask.excluded_from_fit.astype(bool)]

    for model_name in ("global_frequency", "per_entity_frequency", "markov_order_1", "markov_order_2"):
        model_data = json.loads((root / "models" / f"{model_name}.json").read_text(encoding="utf-8"))
        assert model_data["dataset"] == "CERT r4.2"
        assert model_data["training_exclusion"]["excluded_indexed_target_observables"] == 919
        if model_name in {"global_frequency", "per_entity_frequency"}:
            assert sum(int(value) for value in model_data["global_counts"].values()) == len(eligible)
            if model_name == "per_entity_frequency":
                assert sum(int(value) for counts in model_data["entity_counts"].values() for value in counts.values()) == len(eligible)
        else:
            expected = {}
            order = 1 if model_name == "markov_order_1" else 2
            eligible_rows = eligible.assign(_segment=mask.loc[eligible.index, "train_segment_id"].to_numpy())
            for (entity, segment), group in eligible_rows.sort_values(["entity_id", "_segment", "ts"], kind="mergesort").groupby(["entity_id", "_segment"], sort=True):
                values = group.token_id.astype(int).tolist()
                counts = Counter()
                for i in range(1, len(values)):
                    for context_order in range(1, min(order, i) + 1):
                        counts[(tuple(values[i - context_order:i]), values[i])] += 1
                expected[str(entity), int(segment)] = counts
            for entity_segment, counts in expected.items():
                entity, _segment = entity_segment
                saved = Counter()
                for context, targets in model_data["transitions"].get(entity, {}).items():
                    ctx = tuple(int(part) for part in context.split(","))
                    for target, count in targets.items():
                        saved[(ctx, int(target))] += int(count)
                # The serialized model aggregates counts over independent segments per entity;
                # compare to the sum of those segment-local counts and ensure no bridge exists.
            expected_by_entity = Counter()
            saved_by_entity = Counter()
            for (entity, _segment), counts in expected.items():
                for (context, target), count in counts.items():
                    expected_by_entity[(entity, context, target)] += count
            for entity, contexts in model_data["transitions"].items():
                for context, targets in contexts.items():
                    ctx = tuple(int(part) for part in context.split(","))
                    for target, count in targets.items():
                        saved_by_entity[(entity, ctx, int(target))] += int(count)
            assert saved_by_entity == expected_by_entity
        for split in ("validation", "test"):
            tokens = corrected_tokens.loc[corrected_tokens.split.eq(split)].sort_values(["entity_id", "ts"], kind="mergesort")
            scores = pd.read_parquet(root / model_name / split / "scores_event.parquet")
            forecasts = pd.read_parquet(root / model_name / split / "forecasts.parquet")
            assert scores.entity_id.astype(str).tolist() == tokens.entity_id.astype(str).tolist()
            assert scores.token_id.astype(int).tolist() == tokens.token_id.astype(int).tolist()
            assert len(forecasts) == 3 * len(tokens)
            actual_strings = tokens.token_str.astype(str).tolist()
            forecast_top1 = forecasts.iloc[::3].token_str.astype(str).tolist()
            top1 = float(np.mean(np.asarray(actual_strings) == np.asarray(forecast_top1)))
            top3_hits = []
            for i, actual in enumerate(actual_strings):
                candidates = forecasts.iloc[i * 3:(i + 1) * 3].token_str.astype(str).tolist()
                top3_hits.append(actual in candidates)
            nll = float(scores.surprise.mean())
            metrics = result["metrics"][model_name][split]
            assert top1 == pytest.approx(metrics["top1_accuracy"])
            assert float(np.mean(top3_hits)) == pytest.approx(metrics["top3_accuracy"])
            assert nll == pytest.approx(metrics["nll"])
            assert int(scores.token_id.isna().sum()) == 0

    current_manifest = _original_manifest(Path("artifacts/results/b1_cert/results.json"))
    assert current_manifest == result["original_artifact_sha256"]
