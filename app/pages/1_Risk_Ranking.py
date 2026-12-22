from pathlib import Path

import pandas as pd
import streamlit as st

from app.ui import empty_page, setup_page

dataset, start_date, end_date = setup_page("Risk Ranking")
root = Path("artifacts/results/b3_isolation_forest")
if dataset != "CERT r4.2" or not (root / "evaluation_report.json").is_file():
    empty_page("B3 user-day anomaly rankings will appear when the CERT r4.2 Isolation Forest artifacts are available.")
else:
    split = st.radio("Scored period", ["validation", "test"], horizontal=True)
    scores = pd.read_parquet(root / f"{split}_ranked_user_days.parquet")
    scores["day"] = pd.to_datetime(scores.day, utc=True)
    if start_date:
        scores = scores.loc[scores.day.dt.date.ge(start_date)]
    if end_date:
        scores = scores.loc[scores.day.dt.date.le(end_date)]
    st.caption("Higher anomaly scores rank first. Scores support analyst triage; they do not establish wrongdoing.")
    st.dataframe(scores[["rank", "entity_id", "day", "anomaly_score", "total_daily_logons", "after_hours_logons", "distinct_pcs", "device_connection_count", "file_activity_count"]], hide_index=True, use_container_width=True)
