"""AEGIS multi-page analyst console entry point."""

import pandas as pd
import streamlit as st

from app.data import ArtifactError, load_table
from app.ui import selected_day_frame, setup_page

dataset, start_date, end_date = setup_page("Overview")
if dataset is None:
    st.error("No contract artifacts are available under `artifacts/`.")
    st.stop()

try:
    scores = selected_day_frame(load_table("scores_day", dataset=dataset), start_date, end_date)
    events = selected_day_frame(load_table("events", dataset=dataset), start_date, end_date, "ts")
except ArtifactError as exc:
    st.error(str(exc))
    st.stop()

if scores.empty:
    st.info("No score rows fall inside the selected date window.")
    today_rows = scores
else:
    today = scores["day"].max().normalize()
    today_rows = scores[scores["day"].eq(today)]

if "risk" in today_rows and not today_rows.empty:
    cutoff = pd.to_numeric(today_rows["risk"], errors="coerce").median()
    flagged = today_rows[pd.to_numeric(today_rows["risk"], errors="coerce") > cutoff]
else:
    flagged = today_rows.iloc[0:0]

users = events["entity_id"].nunique() if not events.empty else scores["entity_id"].nunique()
event_count = len(events)
st.markdown("### Situation snapshot")
kpi1, kpi2, kpi3 = st.columns(3)
kpi1.metric("Users observed", f"{users:,}")
kpi2.metric("Events in window", f"{event_count:,}")
kpi3.metric("Flagged user-days today", f"{len(flagged):,}")
st.caption("Flagged user-days are rows above the selected day’s median risk score; ‘today’ means the latest score date in the selected window.")

st.markdown("### Top 10 risk ranking")
if today_rows.empty:
    st.info("No daily risk scores are available for the selected window.")
else:
    top = today_rows.sort_values(["risk", "rank"], ascending=[False, True]).head(10)
    top = top[["rank", "entity_id", "risk", "top_reason"]]
    st.dataframe(top, hide_index=True, use_container_width=True, column_config={
        "rank": st.column_config.NumberColumn("Rank", format="%d"),
        "entity_id": st.column_config.TextColumn("User", help="Entity identifier from scores_day"),
        "risk": st.column_config.ProgressColumn("Risk score", min_value=0.0, max_value=1.0, format="%.3f"),
        "top_reason": st.column_config.TextColumn("Top reason"),
    })
st.caption(f"Data note: {dataset} artifacts · {len(events):,} events and {len(scores):,} user-day scores in the selected date window.")
