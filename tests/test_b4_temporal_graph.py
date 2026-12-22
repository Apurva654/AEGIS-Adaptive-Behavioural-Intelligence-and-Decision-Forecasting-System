from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from aegis.features.temporal_graph import GRAPH_FEATURES, build_user_day_graph_features, exact_observable_mask
from aegis.models.run_b4 import GraphIsolationForest


def _events() -> pd.DataFrame:
    return pd.DataFrame({
        "ts": pd.to_datetime(["2025-01-01 08:00Z", "2025-01-01 08:05Z", "2025-01-02 08:00Z", "2025-01-02 08:10Z"], utc=True),
        "entity_id": ["u1"] * 4, "source": ["logon", "device", "logon", "file"],
        "host": ["pc-a", "pc-a", "pc-a", "pc-b"],
        "activity": ["Logon", "Connect", "Logoff", "copy_removable"],
        "_raw_id": ["l1", "d1", "l2", "f1"], "split": ["train"] * 4,
    })


def test_source_typed_edges_daily_counts_and_prefix_rarity_change() -> None:
    features = build_user_day_graph_features(_events(), "train")
    first, second = features.iloc[0], features.iloc[1]
    assert first.graph_unseen_user == 1
    assert first.graph_daily_distinct_pcs == 1
    assert first.graph_daily_logon_events == 1
    assert first.graph_daily_device_events == 1
    assert second.graph_daily_file_events == 1
    assert second.graph_new_pair_count == 1
    assert second.graph_new_typed_edge_count == 1
    assert second.graph_rare_pair_event_count == 0
    assert second.graph_mean_pair_rarity == pytest.approx(-np.log(1 / 3) / 2)
    assert second.graph_mean_log_frequency_change == pytest.approx((np.log(2) + np.log(2 / 3)) / 2)


def test_exact_excluded_training_event_is_removed_before_graph_counts() -> None:
    events = _events()
    details = {("device", "d1"): ("u1", events.ts.iloc[1])}
    mask = exact_observable_mask(events, details)
    eligible = events.loc[~mask].copy()
    features = build_user_day_graph_features(eligible, "train")
    day_one = features.iloc[0]
    assert day_one.graph_daily_user_pc_events == 1
    assert day_one.graph_daily_device_events == 0
    assert day_one.graph_new_pair_count == 1


def test_exact_matching_requires_source_and_validates_user_and_timestamp() -> None:
    events = _events()
    details = {("logon", "l1"): ("u1", events.ts.iloc[0])}
    assert exact_observable_mask(events, details).tolist() == [True, False, False, False]
    with pytest.raises(ValueError, match="Answer detail mismatch"):
        exact_observable_mask(events, {("logon", "l1"): ("wrong", events.ts.iloc[0])})


def test_heldout_statistics_are_frozen_and_unseen_relationship_is_explicit() -> None:
    events = _events()
    training = events.copy()
    validation = pd.DataFrame({
        "ts": pd.to_datetime(["2025-01-03 08:00Z", "2025-01-03 08:01Z"], utc=True),
        "entity_id": ["u1", "u2"], "source": ["logon", "device"],
        "host": ["pc-new", "pc-x"], "activity": ["Logon", "Connect"], "split": ["validation"] * 2,
    })
    one = build_user_day_graph_features(validation, "validation", training)
    mutated_validation = pd.concat([validation, validation.iloc[[0]].assign(host="pc-future", ts=pd.Timestamp("2025-01-04T08:00Z"))], ignore_index=True)
    two = build_user_day_graph_features(mutated_validation, "validation", training)
    assert one.iloc[0][GRAPH_FEATURES].to_dict() == two.iloc[0][GRAPH_FEATURES].to_dict()
    u1 = one.loc[one.entity_id.eq("u1")].iloc[0]
    u2 = one.loc[one.entity_id.eq("u2")].iloc[0]
    assert u1.graph_unseen_user == 0 and u1.graph_new_pair_count == 1
    assert u2.graph_unseen_user == 1 and u2.graph_new_pair_count == 1
    assert u2.graph_mean_pair_rarity == 0
    with pytest.raises(ValueError, match="training events only"):
        build_user_day_graph_features(validation, "validation", pd.concat([training, validation]))


def test_isolation_forest_training_only_reproducible_and_label_free() -> None:
    rows = pd.DataFrame({
        "split": ["train"] * 6,
        **{column: [0, 1, 1, 2, 2, 25] for column in GRAPH_FEATURES},
    })
    val = pd.DataFrame({"split": ["validation", "validation"], **{column: [1, 25] for column in GRAPH_FEATURES}})
    first = GraphIsolationForest(GRAPH_FEATURES, n_estimators=64, contamination=0.2, seed=31).fit(rows)
    second = GraphIsolationForest(GRAPH_FEATURES, n_estimators=64, contamination=0.2, seed=31).fit(rows)
    score = first.score(val)
    assert score.tolist() == pytest.approx(second.score(val).tolist())
    assert score[1] > score[0]
    assert first.model.n_features_in_ == len(GRAPH_FEATURES)
    with pytest.raises(ValueError, match="training user-days only"):
        first.fit(pd.concat([rows, val], ignore_index=True))
    with pytest.raises(ValueError, match="Answer labels"):
        GraphIsolationForest(["scenario"], seed=31).fit(pd.DataFrame({"split": ["train"], "scenario": ["1"]}))
