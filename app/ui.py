"""Shared AEGIS Streamlit shell and visual helpers."""

from __future__ import annotations

from datetime import date, timedelta

import streamlit as st

from app.data import ArtifactError, available_datasets, load_table


DISCLAIMER = "Scores are not verdicts, a human analyst decides."


def setup_page(title: str, artifact_dir: str = "artifacts") -> tuple[str | None, date | None, date | None]:
    st.set_page_config(page_title=f"{title} · AEGIS", page_icon="◈", layout="wide")
    st.markdown("""<style>
    html, body, [class*="css"] { font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
    code, .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
    .stApp { background: #0B1020; }
    [data-testid="stSidebar"] { background: #0D1426; border-right: 1px solid #1F2A44; }
    [data-testid="stMetric"], .empty-card { background: #121A2E; border: 1px solid #1F2A44; border-radius: 16px; padding: 1.25rem; }
    .brand { color: #E6EAF2; font-size: 1.6rem; font-weight: 700; letter-spacing: .12em; }
    .brand span { color: #22D3EE; font-size: .65rem; vertical-align: middle; }
    .dataset-badge { display: inline-block; color: #22D3EE; background: #10293A; border: 1px solid #1F5061; border-radius: 999px; padding: .38rem .75rem; font-size: .82rem; font-weight: 600; margin: .45rem 0 1.2rem; }
    .dataset-missing { color: #FBBF24; border-color: #57451A; background: #282315; }
    .sidebar-label, .page-kicker { color: #8B97B1; font-size: .72rem; letter-spacing: .16em; font-weight: 700; }
    .page-kicker { margin-bottom: -.5rem; }
    .sidebar-foot { color: #8B97B1; border-top: 1px solid #1F2A44; padding-top: 1rem; margin-top: 2rem; font-size: .7rem; line-height: 1.8; letter-spacing: .08em; }
    .disclaimer { color: #D2DAE8; background: #121A2E; border: 1px solid #1F2A44; border-left: 3px solid #22D3EE; padding: .8rem 1rem; border-radius: 10px; margin: -.25rem 0 1.5rem; }
    .empty-card { min-height: 230px; margin-top: 1.25rem; }
    .empty-mark { color: #22D3EE; font-size: 1.4rem; }
    h1, h2, h3 { letter-spacing: -.025em; }
    </style>""", unsafe_allow_html=True)
    datasets = available_datasets(artifact_dir)
    st.sidebar.markdown('<div class="brand">AEGIS <span>●</span></div>', unsafe_allow_html=True)
    st.sidebar.caption("ADAPTIVE BEHAVIOURAL INTELLIGENCE")
    if datasets:
        selected = st.sidebar.selectbox("Data source", datasets, index=0, key="aegis_data_source",
                                        format_func=lambda value: f"{value} · integrated CERT" if value == "CERT r4.2" else f"{value} · demo" if value.casefold() in {"mock", "simulated"} else value)
        badge = f"{selected} · integrated CERT" if selected == "CERT r4.2" else f"{selected} · demo data" if selected.casefold() in {"mock", "simulated"} else selected
        st.sidebar.markdown(f'<div class="dataset-badge">● &nbsp;{badge}</div>', unsafe_allow_html=True)
    else:
        selected = None
        st.sidebar.markdown('<div class="dataset-badge dataset-missing">● &nbsp;No artifacts detected</div>', unsafe_allow_html=True)
    st.sidebar.markdown("<div class='sidebar-label'>DATE WINDOW</div>", unsafe_allow_html=True)
    start, end = _date_selector(selected, artifact_dir)
    st.sidebar.markdown("<div class='sidebar-foot'>OFFLINE ANALYST CONSOLE<br/>Human review required</div>", unsafe_allow_html=True)

    st.markdown(f"<div class='page-kicker'>AEGIS / ANALYST WORKSPACE</div>", unsafe_allow_html=True)
    st.title(title)
    st.markdown(f"<div class='disclaimer'>◈ &nbsp;{DISCLAIMER}</div>", unsafe_allow_html=True)
    return selected, start, end


def _date_selector(dataset: str | None, artifact_dir: str) -> tuple[date | None, date | None]:
    if dataset is None:
        st.sidebar.caption("Date filter is unavailable until artifacts are present.")
        return None, None
    try:
        scores = load_table("scores_day", artifact_dir, dataset)
        days = __import__("pandas").to_datetime(scores["day"], utc=True, errors="coerce").dropna()
        if days.empty:
            raise ArtifactError("scores_day.parquet has no valid dates.")
        lo, hi = days.min().date(), days.max().date()
        chosen = st.sidebar.date_input("From / to", value=(lo, hi), min_value=lo, max_value=hi, key="aegis_date_window")
        if isinstance(chosen, tuple) and len(chosen) == 2:
            return chosen[0], chosen[1]
        if isinstance(chosen, date):
            return chosen, chosen
        return lo, hi
    except ArtifactError as exc:
        st.sidebar.caption(f"Date filter unavailable: {exc}")
        return None, None


def empty_page(message: str) -> None:
    st.markdown("<div class='empty-card'>", unsafe_allow_html=True)
    st.markdown("<div class='empty-mark'>◈</div>", unsafe_allow_html=True)
    st.subheader("Workspace ready")
    st.write(message)
    st.caption("This view uses only the artifacts defined in docs/CONTRACT.md.")
    st.markdown("</div>", unsafe_allow_html=True)


def artifact_status(dataset: str | None, artifact_dir: str = "artifacts") -> None:
    if dataset is None:
        st.error("No dataset marker was found. Add contract-compliant artifacts under `artifacts/`.")
        return
    st.markdown("#### Contract artifacts")
    names = ("events", "labels", "tokens", "scores_event", "scores_day", "forecasts", "results")
    cols = st.columns(4)
    for index, name in enumerate(names):
        try:
            data = load_table(name, artifact_dir, dataset) if name != "results" else None
            if name == "results":
                from app.data import load_results
                data = load_results(artifact_dir, dataset)
            detail = f"{len(data):,} rows" if hasattr(data, "columns") else "summary ready"
            cols[index % 4].success(f"**{name}**\n\n{detail}")
        except ArtifactError as exc:
            cols[index % 4].warning(f"**{name}**\n\n{exc}")


def selected_day_frame(frame, start: date | None, end: date | None, column: str = "day"):
    """Filter daily or timestamped rows to the shared sidebar date window."""
    import pandas as pd

    result = frame.copy()
    result[column] = pd.to_datetime(result[column], utc=True, errors="coerce")
    if start is not None:
        result = result[result[column] >= pd.Timestamp(start, tz="UTC")]
    if end is not None:
        result = result[result[column] < pd.Timestamp(end + timedelta(days=1), tz="UTC")]
    return result


def risk_badges(values):
    """Return relative LOW/MEDIUM/HIGH categories based on the displayed cohort."""
    import pandas as pd

    scores = pd.to_numeric(values, errors="coerce")
    if scores.empty:
        return pd.Series(index=values.index, dtype="string")
    low_cut = scores.quantile(1 / 3)
    high_cut = scores.quantile(2 / 3)
    return scores.map(lambda value: "HIGH" if value >= high_cut else "MEDIUM" if value >= low_cut else "LOW")
