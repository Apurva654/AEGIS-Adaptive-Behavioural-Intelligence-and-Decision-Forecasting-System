"""AEGIS multi-page analyst console entry point."""

from app.ui import artifact_status, empty_page, setup_page

dataset, start_date, end_date = setup_page("Overview")
if dataset is None:
    empty_page("No contract artifacts are available yet. The console is ready for the MOCK artifact set.")
else:
    empty_page(f"Selected source: {dataset}. Choose a workspace from the navigation to explore the analyst views.")
    artifact_status(dataset)
