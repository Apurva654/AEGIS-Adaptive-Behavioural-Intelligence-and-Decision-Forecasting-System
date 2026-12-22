import pandas as pd
import streamlit as st

from app.data import ArtifactError, load_table
from app.ui import risk_badges, selected_day_frame, setup_page


dataset, start_date, end_date = setup_page("Risk Ranking")
if dataset is None:
    st.error("No contract dataset is available.")
    st.stop()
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
scores = scores.sort_values(["day", "rank", "risk"], ascending=[False, True, False])
scores["timeline"] = "Open timeline"
display = scores[["day", "rank", "entity_id", "risk_badge", "risk", "top_reason", "timeline"]]
st.markdown("#### Daily scores")
st.caption("Sort by clicking a column header. Risk badges show relative thirds within the displayed date window.")
selection = st.dataframe(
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
        "risk": st.column_config.ProgressColumn("Risk score", min_value=0.0, max_value=1.0, format="%.3f"),
        "top_reason": st.column_config.TextColumn("Top reason"),
        "timeline": st.column_config.TextColumn("Timeline"),
    },
)
if selection.selection.rows:
    row = display.iloc[selection.selection.rows[0]]
    st.session_state["selected_entity"] = str(row["entity_id"])
    st.page_link("pages/2_User_Timeline.py", label=f"Open {row['entity_id']} timeline", icon="🕒")
else:
    st.caption("Select a row to open that user’s timeline.")
st.caption("Takeaway: relative risk tiers help prioritize review; they are not calibrated probabilities of wrongdoing.")
