"""Pipeline methodology, evaluation charts, and limitations."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from pathlib import Path
import json

from app.data import ArtifactError, load_results
from app.ui import setup_page


dataset, _start_date, _end_date = setup_page("Methodology and Limits")
if dataset is None:
    st.error("No contract dataset is available.")
    st.stop()

try:
    results = load_results(dataset=dataset)
except ArtifactError as exc:
    st.error(str(exc))
    st.stop()

st.subheader("AEGIS pipeline")
st.graphviz_chart("""digraph { rankdir=LR; raw [label=\"Raw events\"]; split [label=\"Time split\"]; token [label=\"Training-only tokens\"]; model [label=\"Fixed models\"]; score [label=\"Behaviour scores\"]; evidence [label=\"Evidence + human review\"]; raw -> split -> token -> model -> score -> evidence; }""")
st.caption("Labels are evaluation-only. Scores describe observed behaviour and do not establish guilt.")

st.subheader("Data and model provenance")
if str(dataset).casefold() == "cert r4.2":
    st.success("CERT r4.2 integrated model outputs · logon, device, and file sources · held-out validation and test scoring")
    st.caption("The B1 corrected tokenizer, B2 GRU forecasts, and B3-plus-graph B4 anomaly model are combined. HTTP and email sources are not present in this run.")
    evaluation_path = Path("artifacts/results/integration_i2/evaluation_report.json")
    try:
        results = json.loads(evaluation_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        results = {}
        st.info("I2 held-out evaluation is unavailable. Run `python -m aegis.evaluation.run_integration`.")
else:
    st.info(f"{dataset} is demo or simulated data; it is separate from CERT r4.2 model results.")

st.subheader("Held-out evaluation")
strategies = results.get("strategies", {})
curve_rows = []
for strategy, value in strategies.items():
    for point in value.get("alert_budget_curve", []) if isinstance(value, dict) else []:
        curve_rows.append({"strategy": strategy, "n": point.get("n"), "share": point.get("share_insiders_caught")})
if curve_rows:
    curve = go.Figure()
    for strategy in sorted({row["strategy"] for row in curve_rows}):
        rows = [row for row in curve_rows if row["strategy"] == strategy]
        curve.add_trace(go.Scatter(x=[row["n"] for row in rows], y=[row["share"] for row in rows], mode="lines", name=strategy))
    curve.update_layout(xaxis_title="Top N user-days reviewed per day", yaxis_title="Share of test insiders caught", yaxis_range=[0, 1], height=360)
    st.plotly_chart(curve, use_container_width=True)
else:
    st.info("Alert-budget curves are unavailable in the current results artifact.")

calibration = results.get("forecast_calibration", {})
bins = calibration.get("bins", []) if isinstance(calibration, dict) else []
if bins:
    chart = go.Figure()
    chart.add_trace(go.Scatter(x=[row["confidence"] for row in bins if row.get("confidence") is not None], y=[row["accuracy"] for row in bins if row.get("accuracy") is not None], mode="lines+markers", name="Observed"))
    chart.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect calibration", line={"dash": "dash"}))
    chart.update_layout(xaxis_title="Mean forecast confidence", yaxis_title="Observed accuracy", xaxis_range=[0, 1], yaxis_range=[0, 1], height=360)
    st.plotly_chart(chart, use_container_width=True)
    st.metric("ECE", f"{float(calibration.get('ece', 0.0)):.4f}")
else:
    st.info("Forecast calibration is unavailable in the current results artifact.")

st.subheader("Limitations")
for limitation in (
    "Risk scores prioritize unusual behaviour; they are not calibrated probabilities of wrongdoing.",
    "The CERT r4.2 integration uses logon, device, and file logs only; HTTP and email data are unavailable.",
    "CERT answer labels are incomplete observable annotations and are used only for evaluation.",
    "Duplicate event timestamps cannot be disambiguated in the canonical forecast schema, so integrated forecast accuracy and calibration are unavailable.",
    "B4 graph features have mixed measured results against B3; no consistent improvement is claimed.",
    "Demo and simulated data do not represent CERT r4.2 results.",
    "A small number of test-period insiders makes evaluation case-study only.",
    "False positives are expected; analysts must review evidence and context.",
    "Cold-start users and unseen behaviour have limited training history.",
):
    st.markdown(f"- {limitation}")

for caveat in results.get("caveats", []):
    st.caption(caveat)
