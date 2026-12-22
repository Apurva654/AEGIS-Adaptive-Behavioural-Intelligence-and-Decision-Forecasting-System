"""B2 GRU unit tests for alignment, isolation, training scope, and metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from aegis.models.gru import (
    GRUConfig, GRUSequenceModel, SequenceSamples, build_evaluation_samples,
    build_training_samples, calculate_metrics, seed_everything,
)


def _fixtures() -> tuple[pd.DataFrame, pd.DataFrame]:
    tokens = pd.DataFrame({
        "ts": pd.date_range("2025-01-01", periods=10, freq="h", tz="UTC"),
        "entity_id": ["a"] * 5 + ["b"] * 5,
        "token_id": [1, 2, 3, 4, 1, 2, 3, 4, 1, 2],
        "split": ["train"] * 6 + ["validation"] * 2 + ["test"] * 2,
    })
    mask = pd.DataFrame({
        "row_index": np.arange(10), "entity_id": tokens.entity_id,
        "ts": tokens.ts, "split": tokens.split,
        "excluded_from_fit": [False, True, False, False, False, False, False, False, False, False],
        "train_segment_id": [0, -1, 1, 1, 1, 0, 0, 0, 0, 0],
    })
    return tokens, mask


def test_tensor_dimensions_and_distribution_normalization() -> None:
    seed_everything(2)
    model = GRUSequenceModel(5, GRUConfig(window_size=4, embedding_dim=3, hidden_dim=6, max_epochs=1))
    logits = model(torch.tensor([[5, 5, 1, 2], [5, 3, 2, 1]], dtype=torch.long))
    assert tuple(logits.shape) == (2, 5)
    distribution = model.predict_next([1, 2])
    assert len(distribution) == 5
    assert sum(distribution.values()) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="shape"):
        model(torch.ones((2, 3), dtype=torch.long))


def test_training_targets_alignment_user_isolation_and_exclusion_segments() -> None:
    tokens, mask = _fixtures()
    samples = build_training_samples(tokens, mask, vocab_size=5, window_size=3)
    # Eligible training targets: row 0, rows 2-5. The excluded row 1 is absent.
    assert samples.token_row_indices.tolist() == [0, 2, 3, 4, 5]
    assert samples.targets.tolist() == [1, 3, 4, 1, 2]
    assert samples.entity_ids.tolist() == ["a", "a", "a", "a", "b"]
    # The two segments around exclusion have independent PAD-only starts.
    assert samples.inputs[1].tolist() == [5, 5, 5]
    assert samples.inputs[2].tolist() == [5, 5, 3]
    # New user begins without user A context.
    assert samples.inputs[3].tolist() == [5, 3, 4]
    # User B starts with no context from user A.
    assert samples.inputs[4].tolist() == [5, 5, 5]
    assert 1 not in samples.token_row_indices.tolist()  # excluded position is not a target


def test_validation_and_test_targets_use_only_their_own_user_split_context() -> None:
    tokens, mask = _fixtures()
    validation = build_evaluation_samples(tokens, "validation", 5, 3)
    test = build_evaluation_samples(tokens, "test", 5, 3)
    assert validation.token_row_indices.tolist() == [6, 7]
    assert validation.targets.tolist() == [3, 4]
    assert validation.inputs[0].tolist() == [5, 5, 5]
    assert validation.inputs[1].tolist() == [5, 5, 3]
    assert test.token_row_indices.tolist() == [8, 9]
    assert test.inputs[0].tolist() == [5, 5, 5]
    assert test.inputs[1].tolist() == [5, 5, 1]
    assert int(mask.excluded_from_fit.sum()) == 1


def test_training_preprocessing_does_not_depend_on_heldout_values() -> None:
    tokens, mask = _fixtures()
    before = build_training_samples(tokens, mask, 5, 3)
    mutated = tokens.copy()
    mutated.loc[mutated.split.ne("train"), "token_id"] = 4
    after = build_training_samples(mutated, mask, 5, 3)
    assert np.array_equal(before.inputs, after.inputs)
    assert np.array_equal(before.targets, after.targets)
    with pytest.raises(ValueError, match="validation or test"):
        build_evaluation_samples(tokens, "train", 5, 3)


def test_fit_rejects_test_samples_and_is_reproducible() -> None:
    train = SequenceSamples(np.asarray([[4, 4], [4, 1], [1, 2]], dtype=np.int64), np.asarray([1, 2, 1]), np.asarray(["u"] * 3), np.arange(3).astype("datetime64[ns]"), np.arange(3), "train")
    val = SequenceSamples(np.asarray([[4, 4], [4, 2]], dtype=np.int64), np.asarray([1, 1]), np.asarray(["u"] * 2), np.arange(2).astype("datetime64[ns]"), np.arange(2), "validation")
    test = SequenceSamples(val.inputs.copy(), val.targets.copy(), val.entity_ids.copy(), val.target_ts.copy(), val.token_row_indices.copy(), "test")
    config = GRUConfig(window_size=2, embedding_dim=4, hidden_dim=5, max_epochs=3, patience=3, batch_size=2, seed=31, num_threads=1)
    seed_everything(config.seed, config.num_threads)
    one = GRUSequenceModel(4, config)
    one.fit(train, val, config)
    seed_everything(config.seed, config.num_threads)
    two = GRUSequenceModel(4, config)
    two.fit(train, val, config)
    assert one.best_epoch == two.best_epoch
    assert one.training_history == two.training_history
    for first, second in zip(one.parameters(), two.parameters(), strict=True):
        assert torch.equal(first, second)
    with pytest.raises(ValueError, match="train samples and validation samples"):
        one.fit(train, test, config)


def test_top1_top3_and_nll_match_known_probabilities() -> None:
    probabilities = np.asarray([[0.7, 0.2, 0.1, 0.0], [0.1, 0.3, 0.4, 0.2]])
    targets = np.asarray([0, 3])
    metrics = calculate_metrics(probabilities, targets)
    assert metrics["n"] == 2
    assert metrics["top1_accuracy"] == pytest.approx(0.5)
    assert metrics["top3_accuracy"] == pytest.approx(1.0)
    assert metrics["nll"] == pytest.approx((-np.log(0.7) - np.log(0.2)) / 2)


def test_corrected_b1_artifacts_are_not_overwritable() -> None:
    from pathlib import Path
    from aegis.models.run_b2 import run_b2

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        run_b2(output_root=Path("artifacts/results/b1_cert_corrected"))


@pytest.mark.skipif(not __import__("pathlib").Path("artifacts/results/b2_gru/results.json").is_file(), reason="real CERT B2 run is unavailable")
def test_real_b2_artifacts_replay_metrics_and_preserve_corrected_b1() -> None:
    import hashlib
    import json
    from pathlib import Path

    output = Path("artifacts/results/b2_gru")
    # B2 was trained against the pre-manifest-refresh corrected B1 snapshot.
    # Keep its artifact audit pinned to that preserved, byte-identical data version.
    corrected = Path("artifacts/results/b1_cert_corrected_pre_hash_refresh")
    result = json.loads((output / "results.json").read_text(encoding="utf-8"))
    config = json.loads((output / "config.json").read_text(encoding="utf-8"))
    assert result["dataset"] == "CERT r4.2"
    assert result["excluded_training_observables"] == 919
    assert result["train_eligible_targets"] == 116126
    assert result["validation_targets"] == 25081
    assert result["test_targets"] == 25082
    assert result["test_used_for_training_or_selection"] is False
    assert config["test_policy"].startswith("test evaluated only after checkpoint selection")
    assert result["corrected_b1_sha256_before"] == result["corrected_b1_sha256_after"]
    assert result["original_b1_sha256_final_verification"]
    for relative, expected in result["corrected_b1_sha256_after"].items():
        actual = hashlib.sha256((corrected / relative).read_bytes()).hexdigest()
        assert actual == expected
    original = Path("artifacts/results/b1_cert")
    for relative, expected in result["original_b1_sha256_final_verification"].items():
        actual = hashlib.sha256((original / relative).read_bytes()).hexdigest()
        assert actual == expected

    tokens = pd.read_parquet(corrected / "tokens.parquet")
    mask = pd.read_parquet(corrected / "exclusion_mask.parquet")
    assert int(mask.excluded_from_fit.sum()) == 919
    assert not mask.loc[mask.split.ne("train"), "excluded_from_fit"].astype(bool).any()
    # Independent replay from persisted event scores and ranked forecasts.
    for split in ("validation", "test"):
        targets = tokens.loc[tokens.split.eq(split)].sort_values(["entity_id", "ts"], kind="mergesort").reset_index(drop=True)
        scores = pd.read_parquet(output / split / "scores_event.parquet")
        forecasts = pd.read_parquet(output / split / "forecasts.parquet")
        assert scores.entity_id.astype(str).tolist() == targets.entity_id.astype(str).tolist()
        assert scores.token_id.astype(int).tolist() == targets.token_id.astype(int).tolist()
        assert len(forecasts) == 3 * len(targets)
        actual = targets.token_str.astype(str).to_numpy()
        forecast_tokens = forecasts.token_str.astype(str).to_numpy().reshape((-1, 3))
        replay = {
            "n": len(scores),
            "top1_accuracy": float(np.mean(forecast_tokens[:, 0] == actual)),
            "top3_accuracy": float(np.mean(np.any(forecast_tokens == actual[:, None], axis=1))),
            "nll": float(scores.surprise.mean()),
        }
        for key in replay:
            assert replay[key] == pytest.approx(result["metrics"][split][key], abs=1e-12)
