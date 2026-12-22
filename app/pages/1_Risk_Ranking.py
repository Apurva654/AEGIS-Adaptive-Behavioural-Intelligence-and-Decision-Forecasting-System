"""Risk ranking from contract scores or the CERT r4.2 B3 model output."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.data import ArtifactError, load_table
from app.ui import risk_badges, selected_day_frame, setup_page


dataset, start_date, end_date = setup_page("Risk Ranking")
if dataset is None:
    st.error("No contract dataset is available.")
    st.stop()

ranking_modes = (
    ["Combined risk", "Sequence score", "B3-plus-graph anomaly score"]
    if str(dataset).casefold() == "cert r4.2"
    else ["Demo combined risk", "Demo sequence score", "Demo anomaly score"]
)
ranking_mode = st.radio("Ranking basis", ranking_modes, index=0, horizontal=True)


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
score_column = {ranking_modes[0]: "risk", ranking_modes[1]: "seq_score", ranking_modes[2]: "if_score"}[ranking_mode]
scores = scores.dropna(subset=[score_column]).sort_values(["day", score_column, "entity_id"], ascending=[False, False, True]).copy()
scores["rank"] = scores.groupby("day", sort=False)[score_column].rank(method="first", ascending=False).astype("int64")
st.caption("CERT r4.2 scores are relative behavioural anomaly ranks for analyst prioritisation, not probabilities of wrongdoing." if str(dataset).casefold() == "cert r4.2" else "Demo data only; these scores are not CERT r4.2 results.")
scores["timeline"] = "Open timeline"
display = scores[["rank", "entity_id", "day", "risk_badge", score_column, "top_reason", "timeline"]].rename(
    columns={score_column: "ranking_score"}
)
open_timeline_link(display)
st.caption("Takeaway: review the cited event evidence and forecast context before acting on any score.")
