"""Tests for the pure Live Replay state helpers."""

from collections import deque

import pandas as pd
import pytest

from app.replay import advance_index, prepare_replay, update_buffer, user_risk


def _frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    events = pd.DataFrame(
        {
            "ts": ["2025-01-02T09:00:00Z", "2025-01-01T19:00:00Z", "2025-01-03T09:00:00Z"],
            "entity_id": ["u2", "u1", "u1"],
            "source": ["logon"] * 3,
            "host": ["pc"] * 3,
            "activity": ["Logon"] * 3,
            "attrs": [{}, {}, {}],
            "dataset": ["simulated"] * 3,
        }
    )
    scores = pd.DataFrame(
        {
            "entity_id": ["u1", "u2"],
            "day": ["2025-01-01", "2025-01-02"],
            "seq_score": [0.1, 0.2],
            "if_score": [0.2, 0.3],
            "risk": [0.4, 0.8],
            "rank": [2, 1],
            "top_reason": ["x", "y"],
        }
    )
    return events, scores


def test_replay_is_sorted_and_filters_to_test_period() -> None:
    events, scores = _frames()
    data = prepare_replay(events, scores, {"test_period_insiders": {"entity_ids": ["u2"]}}, pd.Timestamp("2025-01-01T18:00:00Z"))
    assert data.events["ts"].tolist() == [pd.Timestamp("2025-01-02T09:00:00Z")]
    assert data.prepared_entity_ids == ("u2",)
    assert data.alert_threshold == pytest.approx(0.7)
    assert user_risk(data, "u2", pd.Timestamp("2025-01-02T09:01:00Z")) == 0.8


def test_replay_cursor_and_buffer_are_bounded() -> None:
    assert advance_index(0, 5, 3) == 3
    assert advance_index(-2, 0, 3) == 1
    rows = pd.DataFrame({"id": list(range(25))})
    result = update_buffer(deque(maxlen=20), rows, max_events=20)
    assert len(result) == 20
    assert result[0]["id"] == 5
