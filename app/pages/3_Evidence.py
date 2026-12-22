from pathlib import Path

import pandas as pd
import streamlit as st

from app.ui import empty_page, setup_page

dataset, _start_date, _end_date = setup_page("Evidence")
root = Path("artifacts/results/b3_isolation_forest")
if dataset != "CERT r4.2" or not (root / "evaluation_report.json").is_file():
    empty_page("B3 user-day evidence will appear when the CERT r4.2 Isolation Forest artifacts are available.")
else:
    split = st.radio("Scored period", ["validation", "test"], horizontal=True, key="evidence_split")
    scores = pd.read_parquet(root / f"{split}_ranked_user_days.parquet")
    users = sorted(scores.entity_id.astype(str).unique())
    user = st.selectbox("User", users)
    evidence = scores.loc[scores.entity_id.astype(str).eq(user)].sort_values("anomaly_score", ascending=False)
    st.caption("Feature counts are evidence for review, not a conclusion. Answer-detail observables are incomplete and are not negative labels.")
    st.dataframe(evidence[["rank", "day", "anomaly_score", "total_daily_logons", "after_hours_logons", "distinct_pcs", "device_connection_count", "file_activity_count", "exact_annotated_observable"]], hide_index=True, use_container_width=True)
