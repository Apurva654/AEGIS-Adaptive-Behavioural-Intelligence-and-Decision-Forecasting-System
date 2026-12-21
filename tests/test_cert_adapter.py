"""Fixture tests for the CERT r4.2 adapter; no real CERT data is required."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import pytest

from aegis.adapters.cert import CertAdapter


def _write_fixture(root: Path, answers: Path) -> None:
    root.mkdir(parents=True)
    pd.DataFrame([
        {"id": 2, "date": "01/02/2020 09:00:00", "user": "normal", "pc": "PC-1", "activity": "Logon"},
        {"id": 1, "date": "01/01/2020 09:00:00", "user": "insider", "pc": "PC-1", "activity": "Logon"},
    ]).to_csv(root / "logon.csv", index=False)
    pd.DataFrame([{ "id": 1, "date": "01/01/2020 10:00:00", "user": "insider", "pc": "PC-1", "activity": "connect"}]).to_csv(root / "device.csv", index=False)
    pd.DataFrame([{ "id": 1, "date": "01/01/2020 11:00:00", "user": "insider", "pc": "PC-1", "filename": "secret.docx", "content": "x"}]).to_csv(root / "file.csv", index=False)
    pd.DataFrame([{ "id": 1, "date": "01/01/2020 12:00:00", "user": "insider", "pc": "PC-1", "url": "https://Example.COM/path", "content": "x"}]).to_csv(root / "http.csv", index=False)
    pd.DataFrame([{ "id": 1, "date": "01/01/2020 13:00:00", "user": "insider", "pc": "PC-1", "to": "a", "cc": "", "bcc": "", "from": "b", "size": 10, "attachment_count": 1, "content": "x"}]).to_csv(root / "email.csv", index=False)
    answers.mkdir(parents=True)
    pd.DataFrame([{ "user": "insider", "start": "01/01/2020 00:00:00", "end": "01/03/2020 00:00:00", "scenario": "scenario-1"}]).to_csv(answers / "answers.csv", index=False)


def test_cert_fixture_schema_sort_and_attrs(tmp_path: Path) -> None:
    raw = tmp_path / "cert_r4.2"
    answers = tmp_path / "cert_answers"
    _write_fixture(raw, answers)
    adapter = CertAdapter(raw, answers, normal_user_count=1, seed=17, chunk_size=1)
    events = adapter.load_events()
    labels = adapter.load_labels()
    assert list(events.columns) == ["ts", "entity_id", "source", "host", "activity", "attrs", "dataset"]
    assert events["ts"].is_monotonic_increasing
    assert not events.duplicated(["source", "ts", "entity_id", "host", "activity", "attrs"]).any()
    assert set(labels["entity_id"]) == {"insider"}
    assert events.loc[events["source"] == "file", "activity"].tolist() == ["copy_removable"]
    http_attrs = json.loads(events.loc[events["source"] == "http", "attrs"].iloc[0])
    assert http_attrs["domain"] == "example.com"
    email_attrs = json.loads(events.loc[events["source"] == "email", "attrs"].iloc[0])
    assert email_attrs["size"] == 10


def test_duplicate_source_id_is_rejected(tmp_path: Path) -> None:
    raw = tmp_path / "cert_r4.2"
    answers = tmp_path / "cert_answers"
    _write_fixture(raw, answers)
    duplicate = pd.read_csv(raw / "logon.csv")
    pd.concat([duplicate, duplicate.iloc[[0]]], ignore_index=True).to_csv(raw / "logon.csv", index=False)
    with pytest.raises(ValueError, match=r"Duplicate \(source,id\)"):
        CertAdapter(raw, answers, normal_user_count=1).load_events()


def test_bad_header_is_rejected(tmp_path: Path) -> None:
    raw = tmp_path / "cert_r4.2"
    answers = tmp_path / "cert_answers"
    _write_fixture(raw, answers)
    frame = pd.read_csv(raw / "logon.csv")
    frame["unexpected"] = 1
    frame.to_csv(raw / "logon.csv", index=False)
    with pytest.raises(ValueError, match="Unexpected logon.csv columns"):
        CertAdapter(raw, answers, normal_user_count=1).load_events()


def test_write_artifacts_has_cert_metadata(tmp_path: Path) -> None:
    raw = tmp_path / "cert_r4.2"
    answers = tmp_path / "cert_answers"
    _write_fixture(raw, answers)
    events_path, labels_path = CertAdapter(raw, answers, normal_user_count=1).write_artifacts(tmp_path / "artifacts")
    assert pq.read_schema(events_path).metadata[b"dataset"] == b"CERT r4.2"
    assert pq.read_schema(labels_path).metadata[b"dataset"] == b"CERT r4.2"
