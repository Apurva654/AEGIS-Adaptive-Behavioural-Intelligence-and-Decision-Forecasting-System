from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from aegis.models.b3_isolation_forest import FEATURES, UserDayIsolationForest, aggregate_user_days, exact_observable_mask


def events() -> pd.DataFrame:
    return pd.DataFrame({
        "ts": pd.to_datetime(["2025-01-01 05:59Z", "2025-01-01 06:00Z", "2025-01-01 17:59Z", "2025-01-01 18:00Z", "2025-01-01 12:00Z", "2025-01-01 13:00Z", "2025-01-01 14:00Z"]),
        "entity_id": ["a"] * 7, "source": ["logon"] * 4 + ["device", "device", "file"],
        "host": ["p1", "p1", "p2", "p2", "p3", "p3", "p1"],
        "activity": ["Logon"] * 4 + ["Connect", "Disconnect", "copy_removable"],
    })


def test_user_day_features_and_after_hours_boundaries() -> None:
    table = aggregate_user_days(events(), "train")
    row = table.iloc[0]
    assert row[FEATURES].to_dict() == {"total_daily_logons": 4, "after_hours_logons": 2, "distinct_pcs": 3, "device_connection_count": 2, "file_activity_count": 1}


def test_exact_excluded_events_do_not_contribute_to_training_features() -> None:
    frame = events()
    excluded = pd.Series([True, False, False, False, False, False, False])
    row = aggregate_user_days(frame, "train", excluded).iloc[0]
    assert row.total_daily_logons == 3
    assert row.after_hours_logons == 1
    assert row.distinct_pcs == 3
    assert row.excluded_event_count == 1
    assert row.eligible_event_count == 6


def test_exact_annotation_matching_requires_source_raw_id_and_validates_user_timestamp() -> None:
    frame = events().assign(_raw_id=["l1", "l2", "l3", "l4", "d1", "d2", "f1"])
    details = {("logon", "l1"): ("a", frame.ts.iloc[0])}
    assert exact_observable_mask(frame, details).tolist() == [True, False, False, False, False, False, False]
    with pytest.raises(ValueError, match="Answer detail mismatch"):
        exact_observable_mask(frame, {("logon", "l1"): ("wrong-user", frame.ts.iloc[0])})


def test_user_days_are_user_separated_and_empty_fully_excluded_day_can_be_omitted() -> None:
    frame = pd.concat([events(), events().assign(entity_id="b", ts=lambda x: x.ts + pd.Timedelta(days=1))], ignore_index=True)
    excluded = pd.Series([False] * 7 + [True] * 7)
    days = aggregate_user_days(frame, "train", excluded)
    assert len(days) == 2
    assert days.loc[days.entity_id.eq("b"), "eligible_event_count"].item() == 0
    assert days.loc[days.entity_id.eq("b"), "excluded_event_count"].item() == 7


def test_model_fits_train_only_has_reproducible_high_is_anomalous_scores() -> None:
    train = pd.DataFrame({"entity_id": ["a", "b", "c", "d"], "day": pd.date_range("2025-01-01", periods=4, tz="UTC"), "split": ["train"] * 4,
                         **{key: [1, 1, 2, 30] for key in FEATURES}})
    val = train.iloc[[0, 3]].copy(); val["split"] = "validation"
    one = UserDayIsolationForest(n_estimators=80, contamination=0.25, seed=11).fit(train)
    two = UserDayIsolationForest(n_estimators=80, contamination=0.25, seed=11).fit(train)
    scores = one.score(val)
    assert scores.tolist() == pytest.approx(two.score(val).tolist())
    assert scores[1] > scores[0]
    assert len(one.fit_user_days) == len(train)
    with pytest.raises(ValueError, match="training user-days only"):
        one.fit(pd.concat([train, val], ignore_index=True))


def test_labels_cannot_be_model_features() -> None:
    train = pd.DataFrame({"entity_id": ["a", "b"], "day": pd.date_range("2025-01-01", periods=2, tz="UTC"), "split": ["train"] * 2,
                         **{key: [1, 2] for key in FEATURES}, "scenario": ["x", "y"], "label": [1, 0]})
    model = UserDayIsolationForest(n_estimators=5, seed=3).fit(train)
    assert list(model.fit_user_days.columns) == ["entity_id", "day"]
    assert model.model.n_features_in_ == len(FEATURES)


def test_validation_and_test_events_can_be_aggregated_and_scored() -> None:
    train = aggregate_user_days(events(), "train")
    model = UserDayIsolationForest(n_estimators=10, seed=3).fit(train)
    for split in ("validation", "test"):
        heldout = aggregate_user_days(events(), split)
        assert heldout.split.eq(split).all()
        assert len(model.score(heldout)) == 1
