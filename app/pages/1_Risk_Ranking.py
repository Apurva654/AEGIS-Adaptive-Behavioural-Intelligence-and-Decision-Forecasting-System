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
scores["if_score"] = pd.to_numeric(scores["if_score"], errors="coerce")
scores["risk_badge"] = risk_badges(scores["risk"])

ranking_mode = st.radio(
    "Ranking basis",
    ("Combined risk", "Isolation Forest anomaly"),
    horizontal=True,
    help="Isolation Forest ordering uses the contract's if_score, which is produced upstream and stored in scores_day.parquet.",
)
if ranking_mode == "Isolation Forest anomaly":
    score_column = "if_score"
    score_label = "Isolation Forest score"
    scores = scores.dropna(subset=[score_column])
    if scores.empty:
        st.info("No numeric Isolation Forest scores are available in this date window.")
        st.stop()
    scores = scores.sort_values(["day", score_column, "entity_id"], ascending=[False, False, True])
    scores["display_rank"] = scores.groupby("day", sort=False)[score_column].rank(method="first", ascending=False).astype("int64")
    if str(dataset).casefold() == "cert r4.2":
        st.caption("CERT r4.2 anomaly ranking · higher Isolation Forest scores appear first. Scores are loaded from the contract artifact; the page does not refit a model.")
    else:
        st.caption(f"Isolation Forest score view for {dataset} · higher scores appear first.")
else:
    score_column = "risk"
    score_label = "Combined risk score"
    scores = scores.dropna(subset=[score_column])
    if scores.empty:
        st.info("No numeric combined risk scores are available in this date window.")
        st.stop()
    scores = scores.sort_values(["day", "rank", "risk"], ascending=[False, True, False])
    scores["display_rank"] = scores["rank"].astype("int64")

scores["timeline"] = "Open timeline"
display = scores[["day", "display_rank", "entity_id", "risk_badge", score_column, "top_reason", "timeline"]].rename(
    columns={"display_rank": "rank", score_column: "ranking_score"}
)
st.markdown("#### Daily scores")
st.caption(f"Sort by clicking a column header. Risk badges show relative thirds within the displayed date window; ranking is ordered by {score_label.lower()}.")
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
        "ranking_score": st.column_config.NumberColumn(score_label, format="%.3f"),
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
