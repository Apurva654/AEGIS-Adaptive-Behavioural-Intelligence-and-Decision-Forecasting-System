"""Offline adapter for the CERT Insider Threat Test Dataset r4.2."""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Iterable, Mapping
from urllib.parse import urlparse

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from aegis.core.interfaces import DatasetAdapter

DATASET = "CERT r4.2"
EVENT_COLUMNS = ["ts", "entity_id", "source", "host", "activity", "attrs", "dataset"]
LABEL_COLUMNS = ["entity_id", "start", "end", "scenario", "stealth"]
EXPECTED_HEADERS = {
    "logon": {"id", "date", "user", "pc", "activity"},
    "device": {"id", "date", "user", "pc", "activity"},
    "file": {"id", "date", "user", "pc", "filename", "content"},
    "http": {"id", "date", "user", "pc", "url", "content"},
    "email": {"id", "date", "user", "pc", "to", "cc", "bcc", "from", "size", "attachment_count", "content"},
}
DATE_FORMATS = (
    "%m/%d/%Y %H:%M:%S",
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%dT%H:%M:%S.%f",
)


class CertAdapter(DatasetAdapter):
    """Load CERT r4.2 CSV logs without network access or label leakage."""

    def __init__(
        self,
        raw_root: str | Path = "data/raw/cert_r4.2",
        answers_root: str | Path = "data/raw/cert_answers",
        normal_user_count: int = 30,
        seed: int = 17,
        chunk_size: int = 100_000,
    ) -> None:
        if normal_user_count < 0:
            raise ValueError("normal_user_count must be non-negative")
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        self.raw_root = Path(raw_root)
        self.answers_root = Path(answers_root)
        self.normal_user_count = normal_user_count
        self.seed = seed
        self.chunk_size = chunk_size
        self._labels: pd.DataFrame | None = None
        self._subset: set[str] | None = None
        self._roles: dict[str, str] | None = None

    @classmethod
    def from_config(cls, config: Mapping[str, object]) -> "CertAdapter":
        """Build an adapter from the shared AEGIS config mapping."""
        paths = config.get("paths", {})
        cert = config.get("cert", {})
        if not isinstance(paths, Mapping) or not isinstance(cert, Mapping):
            raise ValueError("config paths and cert sections must be mappings")
        return cls(
            raw_root=cert.get("raw_root", Path(paths.get("raw", "data/raw")) / "cert_r4.2"),
            answers_root=cert.get("answers_root", Path(paths.get("raw", "data/raw")) / "cert_answers"),
            normal_user_count=int(config.get("user_subset_size", 30)),
            seed=int(config.get("seed", 17)),
            chunk_size=int(cert.get("chunk_size", 100_000)),
        )

    def load_events(self) -> pd.DataFrame:
        """Read, validate, subset, normalize, and chronologically sort events."""
        labels = self.load_labels()
        user_subset = self._select_users(labels)
        frames = [self._read_event_file(kind, user_subset) for kind in EXPECTED_HEADERS]
        frames = [frame for frame in frames if not frame.empty]
        if not frames:
            return pd.DataFrame(columns=EVENT_COLUMNS)
        events = pd.concat(frames, ignore_index=True)
        events = events.sort_values(["ts", "entity_id", "source"], kind="mergesort").reset_index(drop=True)
        if events.duplicated(["source", "_raw_id"]).any():
            raise ValueError("Duplicate (source,id) rows found in CERT input")
        return events[EVENT_COLUMNS]

    def load_labels(self) -> pd.DataFrame:
        """Parse the answer key; missing answer files produce an empty table."""
        if self._labels is not None:
            return self._labels.copy()
        answer_path = self._find_answer_file()
        if answer_path is None:
            self._labels = pd.DataFrame(columns=LABEL_COLUMNS)
            print("CERT r4.2 insiders found per scenario: {} (answer key absent)")
            return self._labels.copy()
        raw = pd.read_csv(answer_path, sep=None, engine="python")
        columns = {str(column).strip().lower(): column for column in raw.columns}
        user_column = _first_column(columns, ("user", "entity_id", "user_id", "employee"))
        start_column = _first_column(columns, ("start", "start_date", "begin", "begin_date"))
        end_column = _first_column(columns, ("end", "end_date", "stop", "stop_date"))
        scenario_column = _first_column(columns, ("scenario", "attack", "scenario_id"))
        if not all((user_column, start_column, end_column, scenario_column)):
            raise ValueError(f"Answer key {answer_path} lacks user/start/end/scenario columns")
        labels = pd.DataFrame({
            "entity_id": raw[user_column].astype(str).str.strip(),
            "start": _parse_cert_dates(raw[start_column], f"{answer_path}:start"),
            "end": _parse_cert_dates(raw[end_column], f"{answer_path}:end"),
            "scenario": raw[scenario_column].astype(str).str.strip(),
        })
        labels["stealth"] = True
        labels = labels[LABEL_COLUMNS].sort_values(["entity_id", "start"], kind="mergesort").reset_index(drop=True)
        counts = labels.groupby("scenario")["entity_id"].nunique().to_dict()
        print(f"CERT r4.2 insiders found per scenario: {counts}")
        claim = self._readme_insider_claim()
        if claim is None:
            print("CERT r4.2 README insider claim: not found in local files")
        else:
            observed = labels["entity_id"].nunique()
            print(f"CERT r4.2 README insider claim: {claim}; observed unique insiders: {observed}; match={claim == observed}")
        self._labels = labels
        return labels.copy()

    def write_artifacts(self, output_dir: str | Path = "artifacts") -> tuple[Path, Path]:
        """Write CERT events and labels as Parquet with provenance metadata."""
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        events = self.load_events()
        labels = self.load_labels()
        _write_parquet(events, output / "events.parquet")
        _write_parquet(labels, output / "labels.parquet")
        return output / "events.parquet", output / "labels.parquet"

    def _read_event_file(self, kind: str, users: set[str]) -> pd.DataFrame:
        path = _find_named_csv(self.raw_root, f"{kind}.csv")
        if path is None:
            return pd.DataFrame()
        if kind in {"http", "email"}:
            _assert_header(pd.read_csv(path, nrows=0).columns, EXPECTED_HEADERS[kind], kind)
            chunks = pd.read_csv(path, chunksize=self.chunk_size)
            selected = [self._normalize(kind, chunk[chunk["user"].astype(str).isin(users)]) for chunk in chunks]
            return pd.concat([chunk for chunk in selected if not chunk.empty], ignore_index=True) if selected else pd.DataFrame()
        frame = pd.read_csv(path)
        return self._normalize(kind, frame[frame["user"].astype(str).isin(users)])

    def _normalize(self, kind: str, frame: pd.DataFrame) -> pd.DataFrame:
        _assert_header(frame.columns, EXPECTED_HEADERS[kind], kind)
        if frame.empty:
            return pd.DataFrame(columns=EVENT_COLUMNS + ["_raw_id"])
        attrs = [_event_attrs(kind, row) for row in frame.to_dict("records")]
        normalized = pd.DataFrame({
            "ts": _parse_cert_dates(frame["date"], f"{kind}.csv:date"),
            "entity_id": frame["user"].astype(str).str.strip(),
            "source": kind,
            "host": frame["pc"].astype(str).str.strip(),
            "activity": frame["activity"].astype(str).str.strip() if "activity" in frame else kind,
            "attrs": attrs,
            "dataset": DATASET,
            "_raw_id": frame["id"].astype(str).str.strip(),
        })
        if kind == "file":
            normalized["activity"] = "copy_removable"
        if self._load_roles():
            normalized["attrs"] = [
                _add_role(value, self._roles.get(user))
                for value, user in zip(normalized["attrs"], normalized["entity_id"], strict=True)
            ]
        return normalized

    def _select_users(self, labels: pd.DataFrame) -> set[str]:
        if self._subset is not None:
            return set(self._subset)
        insiders = set(labels["entity_id"].astype(str)) if not labels.empty else set()
        candidates: set[str] = set()
        for kind in EXPECTED_HEADERS:
            path = _find_named_csv(self.raw_root, f"{kind}.csv")
            if path is None:
                continue
            if kind in {"http", "email"}:
                reader = pd.read_csv(path, usecols=["user"], chunksize=self.chunk_size)
                for chunk in reader:
                    candidates.update(chunk["user"].dropna().astype(str).str.strip())
            else:
                candidates.update(pd.read_csv(path, usecols=["user"])["user"].dropna().astype(str).str.strip())
        normals = sorted(candidates - insiders)
        random.Random(self.seed).shuffle(normals)
        self._subset = insiders | set(normals[: self.normal_user_count])
        return set(self._subset)

    def _find_answer_file(self) -> Path | None:
        for path in sorted(self.answers_root.rglob("*")) if self.answers_root.exists() else ():
            if path.suffix.lower() not in {".csv", ".tsv", ".txt"}:
                continue
            try:
                header = pd.read_csv(path, sep=None, engine="python", nrows=0)
            except (OSError, ValueError, UnicodeDecodeError):
                continue
            normalized = {str(column).strip().lower() for column in header.columns}
            if {"scenario"}.issubset(normalized) and normalized.intersection({"user", "entity_id", "user_id"}):
                return path
        return None

    def _load_roles(self) -> dict[str, str]:
        if self._roles is not None:
            return self._roles
        roles: dict[str, str] = {}
        for path in sorted(self.raw_root.rglob("*")) if self.raw_root.exists() else ():
            if not path.is_file() or path.suffix.lower() not in {".csv", ".tsv"}:
                continue
            if path.name.lower() in {f"{kind}.csv" for kind in EXPECTED_HEADERS}:
                continue
            try:
                header = pd.read_csv(path, sep=None, engine="python", nrows=0)
                columns = {str(column).strip().lower(): column for column in header.columns}
                user_column = _first_column(columns, ("user", "user_id", "employee_name", "employee"))
                role_column = _first_column(columns, ("role", "job_role", "title"))
                if not user_column or not role_column:
                    continue
                role_frame = pd.read_csv(path, sep=None, engine="python", usecols=[user_column, role_column])
                roles.update(dict(zip(role_frame[user_column].astype(str).str.strip(), role_frame[role_column].astype(str).str.strip(), strict=True)))
            except (OSError, ValueError, UnicodeDecodeError):
                continue
        self._roles = roles
        return roles

    def _readme_insider_claim(self) -> int | None:
        for path in sorted(self.raw_root.rglob("*")) if self.raw_root.exists() else ():
            if not path.is_file() or path.name.lower() not in {"readme", "readme.txt", "readme.md"}:
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            match = re.search(r"(\d+)\s+(?:unique\s+)?insiders?", text, flags=re.IGNORECASE)
            if match:
                return int(match.group(1))
        return None


def _find_named_csv(root: Path, filename: str) -> Path | None:
    matches = sorted(path for path in root.rglob("*") if path.is_file() and path.name.lower() == filename.lower()) if root.exists() else []
    return matches[0] if matches else None


def _assert_header(columns: Iterable[object], expected: set[str], name: str) -> None:
    actual = {str(column).strip().lower() for column in columns}
    if actual != expected:
        raise ValueError(f"Unexpected {name}.csv columns: expected {sorted(expected)}, got {sorted(actual)}")


def _first_column(columns: dict[str, object], candidates: Iterable[str]) -> object | None:
    return next((columns[name] for name in candidates if name in columns), None)


def _parse_cert_dates(values: pd.Series, field: str) -> pd.Series:
    non_null = values.dropna().astype(str).str.strip()
    sample = non_null.iloc[0] if not non_null.empty else ""
    selected = next((fmt for fmt in DATE_FORMATS if _matches_format(sample, fmt)), None)
    if selected is None:
        raise ValueError(f"Unsupported CERT date format in {field}: {sample!r}")
    parsed = pd.to_datetime(values, format=selected, utc=True, errors="coerce")
    if parsed.isna().any():
        raise ValueError(f"Invalid CERT date in {field}; expected format {selected}")
    return parsed


def _matches_format(value: str, date_format: str) -> bool:
    patterns = {
        DATE_FORMATS[0]: r"^\d{2}/\d{2}/\d{4} \d{2}:\d{2}:\d{2}$",
        DATE_FORMATS[1]: r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$",
        DATE_FORMATS[2]: r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}$",
        DATE_FORMATS[3]: r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d+$",
    }
    return bool(re.match(patterns[date_format], value))


def _event_attrs(kind: str, row: dict[str, object]) -> str:
    attrs: dict[str, object] = {}
    if kind == "http":
        attrs["domain"] = urlparse(str(row["url"])).hostname or ""
    elif kind == "email":
        attrs["size"] = row["size"]
        attrs["attachment_count"] = row["attachment_count"]
    elif kind == "file":
        attrs["filename_extension"] = Path(str(row["filename"])).suffix.lower()
    role = row.get("role")
    if role is not None and str(role).strip():
        attrs["role"] = str(role).strip()
    return json.dumps(attrs, sort_keys=True, default=str)


def _add_role(attrs_json: str, role: str | None) -> str:
    if not role:
        return attrs_json
    attrs = json.loads(attrs_json)
    attrs["role"] = role
    return json.dumps(attrs, sort_keys=True, default=str)


def _write_parquet(frame: pd.DataFrame, path: Path) -> None:
    table = pa.Table.from_pandas(frame, preserve_index=False)
    metadata = dict(table.schema.metadata or {})
    metadata[b"dataset"] = DATASET.encode("utf-8")
    pq.write_table(table.replace_schema_metadata(metadata), path)

