"""Tests for deterministic CERT-shaped simulation."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from aegis.simulate.cert import CERT_FILES, LABEL_COLUMNS, simulate_cert


def test_simulation_is_deterministic(tmp_path: Path) -> None:
    first = simulate_cert(tmp_path / "first", seed=9, users=12, days=8)
    second = simulate_cert(tmp_path / "second", seed=9, users=12, days=8)
    for name in [*CERT_FILES, "users", "labels"]:
        assert (first / f"{name}.csv").read_bytes() == (second / f"{name}.csv").read_bytes()
    assert (first / "simulation_metadata.json").read_bytes() == (second / "simulation_metadata.json").read_bytes()


def test_labels_match_attack_events_and_raw_headers(tmp_path: Path) -> None:
    output = simulate_cert(tmp_path / "simulated", seed=4, users=12, days=10)
    labels = pd.read_csv(output / "labels.csv")
    assert list(labels.columns) == LABEL_COLUMNS
    assert set(labels["dataset"]) == {"simulated"}
    assert set(labels["stealth_level"]) == {"fast_loud", "slow_weeks", "inside_hours"}
    for name, columns in CERT_FILES.items():
        frame = pd.read_csv(output / f"{name}.csv")
        assert list(frame.columns) == columns
        assert frame["id"].is_unique
        assert len(frame) > 0
    logons = pd.read_csv(output / "logon.csv")
    assert set(labels["entity_id"]).issubset(set(logons["user"]))
    metadata = json.loads((output / "simulation_metadata.json").read_text(encoding="utf-8"))
    assert metadata["dataset"] == "simulated"
    assert metadata["optional_scenarios"]["suspicious_account"]["included"] is False


def test_no_attack_variant_has_no_labels(tmp_path: Path) -> None:
    output = simulate_cert(tmp_path / "no_attack", seed=4, users=12, days=5, attacks=False)
    labels = pd.read_csv(output / "labels.csv")
    assert list(labels.columns) == LABEL_COLUMNS
    assert labels.empty
    metadata = json.loads((output / "simulation_metadata.json").read_text(encoding="utf-8"))
    assert metadata["attacks"] is False

