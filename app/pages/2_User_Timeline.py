from datetime import time

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.data import ArtifactError, load_table
from app.ui import selected_day_frame, setup_page


dataset, start_date, end_date = setup_page("User Timeline")
if dataset is None:
    st.error("No contract dataset is available.")
    st.stop()
try:
    events = selected_day_frame(load_table("events", dataset=dataset), start_date, end_date, "ts")
    scores = selected_day_frame(load_table("scores_day", dataset=dataset), start_date, end_date)
except ArtifactError as exc:
    st.error(str(exc))
    st.stop()

if events.empty:
    st.info("No events are available in this date window.")
    st.stop()

entities = sorted(events["entity_id"].dropna().astype(str).unique())
default_entity = st.session_state.get("selected_entity")
index = entities.index(default_entity) if default_entity in entities else 0
entity = st.selectbox("User", entities, index=index, key="timeline_entity")
st.session_state["selected_entity"] = entity
user_events = events[events["entity_id"].astype(str).eq(entity)].copy()
user_events["ts"] = pd.to_datetime(user_events["ts"], utc=True, errors="coerce")
user_events = user_events.dropna(subset=["ts"]).sort_values("ts")
user_scores = scores[scores["entity_id"].astype(str).eq(entity)].copy()

if user_events.empty:
    st.info("No valid event timestamps were found for this user.")
    st.stop()

# User-specific day rhythm: the central 80% of observed local UTC hours.
hours = user_events["ts"].dt.hour + user_events["ts"].dt.minute / 60
usual_start, usual_end = hours.quantile([0.1, 0.9]).tolist()
usual_start = max(0.0, min(23.0, float(usual_start)))
usual_end = max(usual_start + 0.25, min(24.0, float(usual_end)))

flagged_days: set = set()
if not user_scores.empty:
    user_scores["risk"] = pd.to_numeric(user_scores["risk"], errors="coerce")
    daily_cutoffs = scores.groupby("day")["risk"].median()
    flagged_days = {
        pd.Timestamp(row.day).date()
        for row in user_scores.itertuples()
        if pd.notna(row.risk) and row.risk > daily_cutoffs.get(row.day, float("inf"))
    }
user_events["flagged"] = user_events["ts"].dt.date.isin(flagged_days)
user_events["event_type"] = user_events["source"].fillna("unknown").astype(str)

fig = go.Figure()
span_start = user_events["ts"].min().normalize()
span_end = user_events["ts"].max().normalize() + pd.Timedelta(days=1)
for day in pd.date_range(span_start, span_end, freq="D", inclusive="left", tz="UTC"):
    is_weekend = day.weekday() >= 5
    day_end = day + pd.Timedelta(days=1)
    if is_weekend:
        fig.add_vrect(x0=day, x1=day_end, fillcolor="rgba(139,151,177,0.10)", line_width=0, layer="below")
    else:
        for left, right in ((day, day + pd.Timedelta(hours=8)), (day + pd.Timedelta(hours=18), day_end)):
            fig.add_vrect(x0=left, x1=right, fillcolor="rgba(34,211,238,0.07)", line_width=0, layer="below")
    baseline_left = day + pd.Timedelta(hours=usual_start)
    baseline_right = day + pd.Timedelta(hours=usual_end)
    fig.add_vrect(x0=baseline_left, x1=baseline_right, fillcolor="rgba(52,211,153,0.08)", line_width=0, layer="below")

symbols = ("circle", "diamond", "square", "triangle-up", "cross", "hexagon", "star", "x")
types = sorted(user_events["event_type"].unique())
palette = ("#22D3EE", "#A78BFA", "#FBBF24", "#34D399", "#FB7185", "#60A5FA", "#F472B6", "#E6EAF2")
for index, event_type in enumerate(types):
    subset = user_events[user_events["event_type"].eq(event_type)]
    fig.add_trace(go.Scatter(
        x=subset["ts"], y=[event_type] * len(subset), mode="markers", name=event_type,
        marker={"symbol": symbols[index % len(symbols)], "size": 11, "color": palette[index % len(palette)], "line": {"width": 1, "color": "#0B1020"}},
        customdata=subset[["activity", "host", "flagged"]].astype(str).to_numpy(),
        hovertemplate="%{x|%Y-%m-%d %H:%M UTC}<br>Type: %{y}<br>Activity: %{customdata[0]}<br>Host: %{customdata[1]}<br>Flagged day: %{customdata[2]}<extra></extra>",
    ))
flagged_events = user_events[user_events["flagged"]]
if not flagged_events.empty:
    fig.add_trace(go.Scatter(
        x=flagged_events["ts"], y=flagged_events["event_type"], mode="markers", name="Flagged moment",
        marker={"symbol": "circle-open", "size": 20, "color": "#F87171", "line": {"width": 3}},
        hovertemplate="Flagged user-day<br>%{x|%Y-%m-%d %H:%M UTC}<extra></extra>",
    ))

fig.update_layout(
    title=f"Event timeline · {entity}",
    xaxis_title="Timestamp (UTC)", yaxis_title="Event type (source)",
    paper_bgcolor="#121A2E", plot_bgcolor="#121A2E", font={"color": "#E6EAF2", "family": "Inter, sans-serif"},
    legend_title_text="Event type", height=520, margin={"l": 20, "r": 20, "t": 70, "b": 40},
    xaxis={"showgrid": True, "gridcolor": "#1F2A44"}, yaxis={"showgrid": False},
)
st.plotly_chart(fig, use_container_width=True)
st.caption(f"Takeaway: {len(user_events):,} events shown; green bands mark this user’s central observed hours ({usual_start:.1f}–{usual_end:.1f} UTC), cyan bands after-hours, gray bands weekends, and red outlines flagged days.")
