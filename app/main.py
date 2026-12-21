"""Minimal offline placeholder for the future analyst UI."""

from pathlib import Path

import streamlit as st


st.set_page_config(page_title="AEGIS", layout="wide")
st.title("AEGIS")
st.caption("Early-warning triage for human analyst review")
st.info("Data source: MOCK")
st.write("Scores describe behaviour, not guilt. A human analyst decides.")
st.write(f"Artifacts directory: {Path('artifacts').resolve()}")

