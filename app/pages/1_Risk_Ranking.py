"""Risk ranking from contract scores or the CERT r4.2 B3 model output."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from app.data import ArtifactError, load_table
from app.ui import risk_badges, selected_day_frame, setup_page


dataset, start_date, end_date = setup_page("Risk Ranking")
if dataset is None:
    st.error("No contract dataset is available.")
    st.stop()

b3_root = Path("artifacts/results/b3_isolation_forest")
b3_report_path = b3_root / "evaluation_report.json"
b3_available = str(dataset).casefold() == "cert r4.2" and b3_report_path.is_file()
ranking_modes = ["Combined risk (contract)", "Isolation Forest score (contract)"]
if str(dataset).casefold() == "cert r4.2":
    ranking_modes.append("CERT r4.2 Isolation Forest (B3)")
default_mode = ranking_modes.index("CERT r4.2 Isolation Forest (B3)") if b3_available else 0
ranking_mode = st.radio("Ranking basis", ranking_modes, index=default_mode, horizontal=True)


def open_timeline_link(display: pd.DataFrame) -> None:
    """Keep selection-to-timeline navigation shared across ranking views."""
    selected = st.dataframe(
        display,
        hide_index=True,
        use_container_width=True,
        on_select="rerun",
        selection_mode="single-row",
        column_config={
            "day": st.column_config.DateColumn("Date", format="YYYY-MM-DD"),
            "rank": st.column_config.NumberColumn("Rank", format="%d"),
            "entity_id": st.column_config.TextColumn("User"),
            "risk_badge": st.column_config.TextColumn("Risk badge"),
            "ranking_score": st.column_config.NumberColumn("Ranking score", format="%.5f"),
            "top_reason": st.column_config.TextColumn("Top reason"),
            "timeline": st.column_config.TextColumn("Timeline"),
        },
    )
    if selected.selection.rows:
        row = display.iloc[selected.selection.rows[0]]
        st.session_state["selected_entity"] = str(row["entity_id"])
        st.page_link("pages/2_User_Timeline.py", label=f"Open {row['entity_id']} timeline", icon="🕒")
    else:
        st.caption("Select a row to open that user’s timeline.")


if ranking_mode == "CERT r4.2 Isolation Forest (B3)":
    if not b3_report_path.is_file():
        st.info("B3 user-day anomaly rankings will appear when the CERT r4.2 Isolation Forest artifacts are available.")
        st.caption("Takeaway: B3 ranks validation and test user-days by an unsupervised anomaly score; the score supports triage and does not establish wrongdoing.")
        st.stop()
    try:
        report = json.loads(b3_report_path.read_text(encoding="utf-8"))
        if report.get("dataset") != "CERT r4.2" or report.get("status") != "completed":
            raise ValueError("The B3 evaluation report does not identify a completed CERT r4.2 run.")
        split = st.radio("Scored period", ("validation", "test"), horizontal=True)
        score_path = b3_root / f"{split}_ranked_user_days.parquet"
        if not score_path.is_file():
            raise FileNotFoundError(f"Missing B3 {split} rankings: {score_path}")
        scores = pd.read_parquet(score_path)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        st.error(f"Could not load CERT r4.2 B3 ranking artifacts: {exc}")
        st.stop()

    b3_columns = (
        "rank", "entity_id", "day", "anomaly_score", "total_daily_logons",
        "after_hours_logons", "distinct_pcs", "device_connection_count", "file_activity_count",
    )
    missing = [column for column in b3_columns if column not in scores.columns]
    if missing:
        st.error(f"B3 ranked-user-day artifact is missing required columns: {', '.join(missing)}")
        st.stop()
    scores["day"] = pd.to_datetime(scores["day"], utc=True, errors="coerce")
    scores["anomaly_score"] = pd.to_numeric(scores["anomaly_score"], errors="coerce")
    scores = scores.dropna(subset=["day", "anomaly_score"])
    if start_date is not None:
        scores = scores[scores["day"].dt.date >= start_date]
    if end_date is not None:
        scores = scores[scores["day"].dt.date <= end_date]
    if scores.empty:
        st.info(f"No B3 {split} user-day scores are available in this date window.")
        st.stop()
    scores = scores.sort_values(["rank", "anomaly_score", "entity_id"], ascending=[True, False, True]).copy()
    scores["risk_badge"] = risk_badges(scores["anomaly_score"])
    scores["timeline"] = "Open timeline"
    display = scores[[
        "rank", "entity_id", "day", "risk_badge", "anomaly_score", "total_daily_logons",
        "after_hours_logons", "distinct_pcs", "device_connection_count", "file_activity_count", "timeline",
    ]].rename(columns={"anomaly_score": "ranking_score"})
    st.caption("Higher anomaly scores rank first. B3 fits on eligible training user-days and displays the selected validation or test split.")
    open_timeline_link(display)
    st.caption("Takeaway: the Isolation Forest highlights unusual user-day activity for analyst review; it does not establish wrongdoing.")
else:
    try:
        scores = selected_day_frame(load_table("scores_day", dataset=dataset), start_date, end_date)
    except ArtifactError as exc:
        st.error(str(exc))
        st.stop()

    if scores.empty:
        st.info("No daily scores are available in this date window.")
        st.stop()
    scores["risk"] = pd.to_numeric(scores["risk"], errors="coerce")
    scores["risk_badge"] = risk_badges(scores["risk"])
    if ranking_mode == "Isolation Forest score (contract)":
        scores["if_score"] = pd.to_numeric(scores["if_score"], errors="coerce")
        scores = scores.dropna(subset=["if_score"])
        if scores.empty:
            st.info("No numeric Isolation Forest scores are available in this date window.")
            st.stop()
        scores = scores.sort_values(["day", "if_score", "entity_id"], ascending=[False, False, True]).copy()
        scores["rank"] = scores.groupby("day", sort=False)["if_score"].rank(method="first", ascending=False).astype("int64")
        score_column = "if_score"
        st.caption("Contract Isolation Forest ordering uses `scores_day.if_score`; higher scores appear first.")
    else:
        scores = scores.dropna(subset=["risk"])
        if scores.empty:
            st.info("No numeric combined risk scores are available in this date window.")
            st.stop()
        scores = scores.sort_values(["day", "rank", "risk"], ascending=[False, True, False]).copy()
        score_column = "risk"
        st.caption("Combined risk ordering uses the contract `risk` and `rank` fields.")
    scores["timeline"] = "Open timeline"
    display = scores[["rank", "entity_id", "day", "risk_badge", score_column, "top_reason", "timeline"]].rename(
        columns={score_column: "ranking_score"}
    )
    open_timeline_link(display)
    st.caption("Takeaway: relative risk tiers help prioritize review; scores are not calibrated probabilities of wrongdoing.")
