"""Fixed-model chronological replay for the demo."""

from __future__ import annotations

from collections import deque

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from aegis.core.config import load_config
from app.data import ArtifactError, load_results, load_table
from app.replay import advance_index, prepare_replay, update_buffer, user_risk
from app.ui import setup_page


dataset, _start_date, _end_date = setup_page("Live Replay")
if dataset is None:
    st.error("No contract dataset is available.")
    st.stop()

try:
    events = load_table("events", dataset=dataset)
    scores = load_table("scores_day", dataset=dataset)
    results = load_results(dataset=dataset)
    validation_end = pd.Timestamp(
        load_config("configs/default.yaml").raw["split_dates"]["validation_end"], utc=True
    )
except (ArtifactError, KeyError, TypeError, ValueError) as exc:
    st.error(str(exc))
    st.stop()

replay = prepare_replay(events, scores, results, validation_end)
if replay.events.empty:
    st.info("No test-period events are available for replay. Generate test-period score artifacts first.")
    st.caption("Replay uses the fixed stored model outputs; it does not perform online learning.")
    st.stop()

state_key = f"replay_{dataset}"
if st.session_state.get("replay_state_key") != state_key:
    st.session_state.update(
        {
            "replay_state_key": state_key,
            "replay_index": 0,
            "replay_playing": False,
            "replay_speed": 1,
            "replay_buffer": deque(maxlen=20),
            "replay_alerts": [],
            "replay_entity": replay.prepared_entity_ids[0]
            if replay.prepared_entity_ids
            else str(replay.events["entity_id"].iloc[0]),
        }
    )

st.markdown("#### Fixed-model replay")
st.caption("Events are replayed in test-period time order. The stored model is fixed; replay never updates or retrains it.")
control1, control2, control3, control4 = st.columns(4)
with control1:
    if st.button("Play" if not st.session_state.replay_playing else "Pause", use_container_width=True):
        st.session_state.replay_playing = not st.session_state.replay_playing
with control2:
    speed = st.selectbox(
        "Speed", [1, 5, 20, 100], index=[1, 5, 20, 100].index(st.session_state.replay_speed),
        format_func=lambda value: f"{value}x batch", label_visibility="collapsed"
    )
    st.session_state.replay_speed = speed
with control3:
    if st.button("Next batch", use_container_width=True):
        st.session_state.replay_playing = False
        st.session_state.replay_index = advance_index(st.session_state.replay_index, speed, len(replay.events))
with control4:
    if st.button("Reset", use_container_width=True):
        st.session_state.replay_playing = False
        st.session_state.replay_index = 0
        st.session_state.replay_buffer = deque(maxlen=20)
        st.session_state.replay_alerts = []

if replay.prepared_entity_ids:
    demo_entity = st.selectbox("Demo mode: prepared insider case", replay.prepared_entity_ids, index=0)
    if st.button("Jump to prepared case"):
        st.session_state.replay_entity = demo_entity
        matches = replay.events[replay.events["entity_id"].astype(str).eq(demo_entity)]
        if not matches.empty:
            st.session_state.replay_index = int(matches.index[0]) + 1
else:
    st.caption("Demo mode is unavailable because results.json contains no prepared test-period insider IDs.")


def _advance_and_render() -> None:
    """Advance one automatic batch and render the live state."""
    if st.session_state.replay_playing:
        start = st.session_state.replay_index
        end = advance_index(start, st.session_state.replay_speed, len(replay.events))
        batch = replay.events.iloc[start:end]
        st.session_state.replay_index = end
        for row in batch.to_dict("records"):
            timestamp = pd.Timestamp(row["ts"])
            risk = user_risk(replay, str(row["entity_id"]), timestamp)
            if risk is not None and risk >= replay.alert_threshold:
                st.session_state.replay_alerts.append(
                    {"ts": timestamp, "entity_id": row["entity_id"], "risk": risk, "activity": row.get("activity", "")}
                )
        selected_rows = batch[batch["entity_id"].astype(str).eq(str(st.session_state.replay_entity))]
        st.session_state.replay_buffer = update_buffer(st.session_state.replay_buffer, selected_rows, 20)
        if end >= len(replay.events):
            st.session_state.replay_playing = False

    selected = str(st.session_state.replay_entity)
    current = replay.events.iloc[max(st.session_state.replay_index - 1, 0)]
    risk = user_risk(replay, selected, pd.Timestamp(current["ts"]))
    gauge = go.Figure(go.Indicator(mode="gauge+number", value=float(risk or 0.0), title={"text": f"{selected} stored risk"}, gauge={"axis": {"range": [0, 1]}, "bar": {"color": "#22D3EE"}}))
    gauge.update_layout(height=250, margin={"l": 20, "r": 20, "t": 50, "b": 10}, paper_bgcolor="#121A2E", font={"color": "#E6EAF2"})
    left, right = st.columns([1, 2])
    with left:
        st.plotly_chart(gauge, use_container_width=True)
        st.metric("Replay position", f"{st.session_state.replay_index:,} / {len(replay.events):,}")
        st.caption("Risk is a stored behaviour score, not a guilt determination.")
    with right:
        st.markdown("#### Live alert feed")
        alerts = pd.DataFrame(list(reversed(st.session_state.replay_alerts[-20:])))
        st.info("No replay alerts yet.") if alerts.empty else st.dataframe(alerts, hide_index=True, use_container_width=True)
        st.markdown("#### Selected-user buffer - last 20 events")
        st.dataframe(pd.DataFrame(list(st.session_state.replay_buffer)), hide_index=True, use_container_width=True)


if hasattr(st, "fragment"):
    @st.fragment(run_every="1s")
    def live_fragment() -> None:
        _advance_and_render()

    live_fragment()
else:
    _advance_and_render()
