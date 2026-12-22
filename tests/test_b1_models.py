"""B1 frequency and Markov model contract, leakage, and scoring tests."""

from __future__ import annotations

import json
import math

import pandas as pd
import pytest
import pyarrow.parquet as pq

from aegis.models.frequency_models import FrequencyModel
from aegis.models.markov_models import MarkovModel
from aegis.models.run_b1 import run_b1
from aegis.scoring.event_surprise import score_events_and_forecast


def _tokens() -> pd.DataFrame:
    rows = []
    examples = {
        "u1": ([1, 2, 1, 2, 3], [3, 3]),
        "u2": ([1, 1, 2, 1, 1], [2, 3]),
    }
    ts = pd.Timestamp("2025-01-01", tz="UTC")
    for entity, (train, test) in examples.items():
        for split, values in (("train", train), ("test", test)):
            for index, token in enumerate(values):
                rows.append({"ts": ts + pd.Timedelta(days=(0 if split == "train" else 1), minutes=index),
                             "entity_id": entity, "token_id": token, "token_str": str(token),
                             "gap_seconds": 60.0, "split": split})
    return pd.DataFrame(rows)


def test_frequency_global_and_entity_distributions_normalize_and_fallback() -> None:
    model = FrequencyModel(smoothing=0.5, per_entity=True)
    model.fit(_tokens())
    global_p = model.predict_next([])
    user_p = model.predict_next_for_entity([], "u1")
    unseen_p = model.predict_next_for_entity([], "new-user")
    assert sum(global_p.values()) == pytest.approx(1.0)
    assert sum(user_p.values()) == pytest.approx(1.0)
    assert unseen_p == global_p
    assert user_p != global_p


@pytest.mark.parametrize("order", [1, 2])
def test_markov_transitions_are_entity_isolated_and_normalized(order: int) -> None:
    model = MarkovModel(order=order, smoothing=0.25)
    model.fit(_tokens())
    prediction = model.predict_next_for_entity([1, 2], "u1")
    assert sum(prediction.values()) == pytest.approx(1.0)
    assert set(model.transitions) == {"u1", "u2"}
    # Every target has a training context; holdout 3 -> 3 must not enter the model.
    assert (3,) not in model.transitions["u1"]
    assert model.transitions["u1"].get((3,), {}) == {}


def test_second_order_falls_back_to_entity_first_order_then_frequency() -> None:
    model = MarkovModel(order=2, smoothing=0.2)
    model.fit(_tokens())
    # Entity u1 has a first-order context (2), while unseen entity falls back globally.
    assert model.predict_next_for_entity([2], "u1") == model._distribution(model.transitions["u1"][(2,)])
    unseen = model.predict_next_for_entity([999, 999], "unknown")
    assert sum(unseen.values()) == pytest.approx(1.0)


def test_heldout_tokens_do_not_change_fitted_parameters_and_unseen_context_is_safe() -> None:
    original = _tokens()
    changed = pd.concat([original, pd.DataFrame([{
        "ts": pd.Timestamp("2025-01-05", tz="UTC"), "entity_id": "new", "token_id": 99,
        "token_str": "unseen", "gap_seconds": 0.0, "split": "test",
    }])], ignore_index=True)
    left, right = MarkovModel(2, 0.1), MarkovModel(2, 0.1)
    left.fit(original)
    right.fit(changed)
    assert left.vocabulary == right.vocabulary
    assert left.transitions == right.transitions
    assert sum(right.predict_next_for_entity([999, 888], "unknown").values()) == pytest.approx(1.0)
    assert 99 not in right.vocabulary


def test_surprise_is_negative_log_probability_and_forecasts_top_three() -> None:
    model = FrequencyModel(smoothing=1.0)
    tokens = _tokens()
    model.fit(tokens)
    scores, forecasts = score_events_and_forecast(model, tokens[tokens.split.eq("test")], {1: "one", 2: "two", 3: "three"})
    assert list(scores.columns) == ["ts", "entity_id", "token_id", "p_actual", "surprise"]
    assert list(forecasts.columns) == ["entity_id", "ts", "rank", "token_str", "prob"]
    assert (scores.surprise == -scores.p_actual.map(math.log)).all()
    assert forecasts.groupby(["entity_id", "ts"]).size().eq(3).all()
    assert forecasts.groupby(["entity_id", "ts"])["rank"].min().eq(1).all()


def test_run_b1_writes_dataset_tagged_contract_artifacts(tmp_path) -> None:
    source = tmp_path / "tokens.parquet"
    frame = _tokens()
    frame.to_parquet(source)
    # inject dataset metadata as required by the runner
    import pyarrow as pa
    table = pa.Table.from_pandas(frame, preserve_index=False)
    pq.write_table(table.replace_schema_metadata({b"dataset": b"MOCK"}), source)
    scores, forecasts = run_b1(source, output_dir=tmp_path / "out")
    assert len(scores) == len(frame)
    assert set(forecasts["rank"]) == {1, 2, 3}
    for name in ("scores_event", "forecasts"):
        assert pq.read_schema(tmp_path / "out" / f"{name}.parquet").metadata[b"dataset"] == b"MOCK"
    payload = json.loads((tmp_path / "out" / "models" / "markov_order_2.json").read_text())
    assert payload["dataset"] == "MOCK"
    assert payload["config"] == {"order": 2, "smoothing": 0.1, "entity_isolated": True}
