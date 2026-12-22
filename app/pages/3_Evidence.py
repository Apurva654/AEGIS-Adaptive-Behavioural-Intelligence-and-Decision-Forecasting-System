"""Traceable, uncertainty-aware evidence for a selected AEGIS user-day."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import pyarrow.parquet as pq
import streamlit as st

from aegis.evidence import BehavioralEvidenceBuilder
from app.data import ArtifactError, load_results, load_table
from app.ui import setup_page


dataset, start_date, end_date = setup_page("Evidence")
if dataset is None:
    st.error("No contract dataset is available.")
    st.stop()

try:
    events = load_table("events", dataset=dataset)
except ArtifactError as exc:
    st.error(str(exc))
    st.stop()


def optional_artifact(name: str) -> tuple[pd.DataFrame, str | None]:
    try:
        return load_table(name, dataset=dataset), None
    except ArtifactError as exc:
        return pd.DataFrame(), str(exc)


scores_day, scores_day_error = optional_artifact("scores_day")
scores_event, scores_event_error = optional_artifact("scores_event")
tokens, tokens_error = optional_artifact("tokens")
forecasts, forecasts_error = optional_artifact("forecasts")
try:
    results = load_results(dataset=dataset)
except ArtifactError:
    results = {}

b3_root = Path("artifacts/results/b3_isolation_forest")
b3_report_path = b3_root / "evaluation_report.json"
b3_available = str(dataset).casefold() == "cert r4.2" and b3_report_path.is_file()
use_b3 = False
if b3_available:
    use_b3 = st.toggle("Use CERT r4.2 B3 Isolation Forest user-days", value=True)

b3_scores = pd.DataFrame()
b3_split = None
if use_b3:
    try:
        report = json.loads(b3_report_path.read_text(encoding="utf-8"))
        if report.get("dataset") != "CERT r4.2" or report.get("status") != "completed":
            raise ValueError("B3 evaluation report does not identify a completed CERT r4.2 run.")
        b3_split = st.radio("Scored period", ("validation", "test"), horizontal=True, key="evidence_b3_split")
        b3_path = b3_root / f"{b3_split}_ranked_user_days.parquet"
        if not b3_path.is_file():
            raise FileNotFoundError(f"Missing B3 {b3_split} ranking at {b3_path}")
        marker = (pq.read_schema(b3_path).metadata or {}).get(b"dataset")
        if marker is None or marker.decode("utf-8", errors="replace") != "CERT r4.2":
            raise ValueError(f"B3 ranking {b3_path} is missing the CERT r4.2 dataset marker.")
        b3_scores = pd.read_parquet(b3_path)
        required = {"entity_id", "day", "rank", "anomaly_score"}
        if not required.issubset(b3_scores.columns):
            raise ValueError(f"B3 ranking is missing columns: {sorted(required - set(b3_scores.columns))}")
        b3_scores["day"] = pd.to_datetime(b3_scores["day"], utc=True, errors="coerce").dt.floor("D")
        b3_scores = b3_scores.dropna(subset=["day"])
    except Exception as exc:
        st.error(f"Could not load CERT r4.2 B3 user-day rows: {exc}")
        st.stop()

if use_b3:
    candidates = b3_scores.copy()
    score_name = "anomaly_score"
else:
    if scores_day.empty:
        st.error(scores_day_error or "No scores_day artifact is available.")
        st.stop()
    candidates = scores_day.copy()
    candidates["day"] = pd.to_datetime(candidates["day"], utc=True, errors="coerce").dt.floor("D")
    candidates = candidates.dropna(subset=["day"])
    score_name = "risk"

if start_date is not None:
    candidates = candidates[candidates["day"].dt.date >= start_date]
if end_date is not None:
    candidates = candidates[candidates["day"].dt.date <= end_date]
if candidates.empty:
    st.info("No scored user-days are available in the selected date window.")
    st.stop()

users = sorted(candidates["entity_id"].astype(str).unique())
default_user = st.session_state.get("selected_entity")
user_index = users.index(default_user) if default_user in users else 0
user = st.selectbox("User", users, index=user_index, key="evidence_user")
user_days = candidates[candidates["entity_id"].astype(str).eq(user)].sort_values("day", ascending=False)
day_values = list(user_days["day"].drop_duplicates())
chosen_day = st.selectbox("User-day", day_values, format_func=lambda value: pd.Timestamp(value).strftime("%Y-%m-%d UTC"), key="evidence_day")
selected_rows = user_days[user_days["day"].eq(chosen_day)]
selected_row = selected_rows.sort_values(score_name, ascending=False).iloc[0]
last_n = st.slider("Earlier events to show", min_value=1, max_value=30, value=10)

bundle = {
    "events": events,
    "scores_day": scores_day,
    "scores_event": scores_event,
    "tokens": tokens,
    "day": chosen_day,
    "results": results,
    "b3_user_day": selected_row.to_dict() if use_b3 else None,
}
try:
    evidence = BehavioralEvidenceBuilder(last_n=last_n).build(user, bundle, forecasts)
except (ValueError, KeyError, TypeError) as exc:
    st.error(f"Could not build traceable evidence for this user-day: {exc}")
    st.stop()

st.markdown("#### Selected user-day")
if use_b3:
    metric_columns = st.columns(3)
    metric_columns[0].metric("B3 anomaly score", f"{float(selected_row['anomaly_score']):.5f}")
    metric_columns[1].metric("B3 rank", f"{int(selected_row['rank']):,}")
    metric_columns[2].metric("Period", str(b3_split).title())
else:
    metric_columns = st.columns(3)
    metric_columns[0].metric("Combined risk", f"{float(selected_row['risk']):.4f}")
    metric_columns[1].metric("Rank", f"{int(selected_row['rank']):,}")
    metric_columns[2].metric("Top reason", str(selected_row["top_reason"]))

moment = evidence["flagged_moment"]
st.markdown("#### Flagged moment")
st.write(f"**{moment['ts']}** · `{moment['source']}` / `{moment['activity']}` · host `{moment['host']}`")
st.caption(f"Selection rule: {moment['basis']}. Source: {moment['ref']}.")

st.markdown("#### Recent events and rarity")
st.caption(f"The table shows up to {last_n} user events before the selected moment. Frequencies use earlier rows in the loaded events artifact; peer counts use events with the same recorded role when available.")
context_rows = evidence["last_events_before_moment"]
if context_rows:
    table_rows = []
    for item in context_rows:
        own = item["user_frequency"]
        peers = item["peer_frequency"]
        table_rows.append({
            "Timestamp (UTC)": item["ts"],
            "Event type": f"{item['source']} / {item['activity']}",
            "Host": item["host"],
            "User history": f"{own['count_before_moment']} / {own['total_before_moment']}" + (f" ({own['rate']:.1%})" if own["rate"] is not None else ""),
            "Same-role peers": f"{peers['count_before_moment']} / {peers['total_before_moment']}" + (f" ({peers['rate']:.1%})" if peers["rate"] is not None else "") if evidence["peer_comparison"]["status"] == "computed" else "Unavailable",
            "Source row": item["ref"],
        })
    st.dataframe(pd.DataFrame(table_rows), hide_index=True, use_container_width=True)
else:
    st.info("No earlier event rows were available before the selected moment.")
flagged = evidence["flagged_event"]
st.markdown("**Selected event frequency**")
own = flagged["user_frequency"]
peer = flagged["peer_frequency"]
st.write(f"`{flagged['source']} / {flagged['activity']}` appears in **{own['count_before_moment']} of {own['total_before_moment']}** earlier events for this user.")
if evidence["peer_comparison"]["status"] == "computed":
    st.write(f"Among same-role peers ({peer['role']}), it appears in **{peer['count_before_moment']} of {peer['total_before_moment']}** earlier event rows.")
else:
    st.info("Peer rarity is unavailable: event attrs contain no role for this user, and the artifact contract has no cluster field.")
st.caption(f"Source row: {flagged['ref']} · peer basis: {evidence['peer_comparison']['peer_basis']}.")

st.markdown("#### Next-event forecast")
if evidence["top_forecasts"]:
    forecast_frame = pd.DataFrame(evidence["top_forecasts"])
    figure = px.bar(
        forecast_frame.sort_values("rank", ascending=True),
        x="prob", y="token_str", orientation="h", text="prob",
        title="Top 3 next-event probabilities",
        labels={"prob": "Model-reported probability", "token_str": "Forecast next event"},
    )
    figure.update_traces(texttemplate="%{text:.1%}", textposition="outside", marker_color="#22D3EE")
    figure.update_layout(
        paper_bgcolor="#121A2E", plot_bgcolor="#121A2E", font={"color": "#E6EAF2"},
        xaxis={"range": [0, 1], "title": "Model-reported probability", "gridcolor": "#1F2A44"},
        yaxis={"title": "Forecast next event"}, showlegend=False,
    )
    st.plotly_chart(figure, use_container_width=True)
    st.caption("Takeaway: these are the three highest-ranked probabilities stored for the selected entity and timestamp.")
else:
    st.info(forecasts_error or "No forecast rows match the selected entity and flagged timestamp.")
    st.caption("Takeaway: no next-event probabilities can be shown for this flagged moment.")

actual = evidence["actual_probability"]
st.markdown("#### Probability assigned to what happened")
if actual["status"] == "available":
    actual_token = f" · `{actual['token_str']}`" if actual.get("token_str") else ""
    st.metric("Model probability for actual event", f"{actual['prob']:.1%}" + actual_token)
    st.caption(f"Source: {actual['ref']}.")
else:
    st.info(actual["reason"])
if scores_event_error or tokens_error:
    st.caption("Actual-token matching needs scores_event and token artifacts; missing artifact messages are not treated as zero probability.")
st.caption(evidence["calibration_note"])

st.markdown("#### Main reasons")
for reason in evidence["reasons"]:
    st.markdown(f"- {reason['text']}  \n  Source: `{reason['ref']}`")

st.markdown("#### Suggested check")
st.write(evidence["suggested_check"]["text"])
st.caption("Source: " + "; ".join(evidence["suggested_check"]["refs"]))

st.info(f"Uncertainty: {evidence['uncertainty_note']}")
st.warning(evidence["caveat"])
