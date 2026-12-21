"""Training-only behavioural tokenization."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import pandas as pd

from aegis.core.interfaces import Tokenizer

UNKNOWN_TOKEN = "<UNK>"


class BehaviorTokenizer(Tokenizer):
    """Encode event behaviour using statistics fitted only on training rows."""

    def __init__(self, max_vocab: int = 256) -> None:
        if max_vocab < 2:
            raise ValueError("max_vocab must be at least 2")
        self.max_vocab = max_vocab
        self.token_to_id: dict[str, int] = {UNKNOWN_TOKEN: 0}
        self.own_pc: dict[str, str] = {}
        self.domain_counts: dict[str, dict[str, int]] = {}
        self._fitted = False

    def fit(self, events: pd.DataFrame) -> None:
        """Fit own-PC, domain counts, and vocabulary using training events only."""
        train = _training_rows(events)
        if train.empty:
            raise ValueError("Cannot fit tokenizer on empty training data")
        ordered = train.sort_values(["entity_id", "ts"], kind="mergesort")
        self.own_pc = _most_frequent_pc(ordered)
        self.domain_counts = _domain_counts(ordered)
        raw_tokens = [_token_string(row, self.own_pc, self.domain_counts) for row in ordered.to_dict("records")]
        counts = Counter(raw_tokens)
        ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))[: self.max_vocab - 1]
        self.token_to_id = {UNKNOWN_TOKEN: 0}
        self.token_to_id.update({token: index for index, (token, _) in enumerate(ranked, start=1)})
        reserved = [
            f"web_new|{time_bucket}|{pc_bucket}"
            for time_bucket in ("work_hours", "after_hours", "weekend")
            for pc_bucket in ("own_pc", "other_pc")
        ]
        for token in reserved:
            if token not in self.token_to_id and len(self.token_to_id) < self.max_vocab:
                self.token_to_id[token] = len(self.token_to_id)
        self._fitted = True

    def transform(self, events: pd.DataFrame) -> pd.DataFrame:
        """Transform events deterministically, mapping unseen combinations to `<UNK>`."""
        if not self._fitted:
            raise RuntimeError("Tokenizer must be fitted before transform")
        required = {"ts", "entity_id", "host", "activity"}
        missing = required - set(events.columns)
        if missing:
            raise ValueError(f"Events missing tokenizer columns: {sorted(missing)}")
        result = events.copy()
        result["ts"] = pd.to_datetime(result["ts"], utc=True, errors="raise")
        result = result.sort_values(["entity_id", "ts"], kind="mergesort").reset_index(drop=True)
        result["gap_seconds"] = result.groupby("entity_id", sort=False)["ts"].diff().dt.total_seconds().fillna(0.0)
        strings = [_token_string(row, self.own_pc, self.domain_counts) for row in result.to_dict("records")]
        result["token_id"] = [self.token_to_id.get(value, 0) for value in strings]
        result["token_str"] = [value if value in self.token_to_id else UNKNOWN_TOKEN for value in strings]
        if "split" not in result.columns:
            result["split"] = "unsplit"
        return result[["ts", "entity_id", "token_id", "token_str", "gap_seconds", "split"]]

    def save_vocab(self, path: str | Path, dataset: str = "unknown") -> Path:
        """Save vocabulary and training statistics as JSON."""
        if not self._fitted:
            raise RuntimeError("Cannot save an unfitted tokenizer")
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "dataset": dataset,
            "unknown_token": UNKNOWN_TOKEN,
            "max_vocab": self.max_vocab,
            "token_to_id": self.token_to_id,
            "own_pc": self.own_pc,
            "domain_counts": self.domain_counts,
        }
        output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return output

    @classmethod
    def load_vocab(cls, path: str | Path) -> "BehaviorTokenizer":
        """Load a saved vocabulary without refitting."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        tokenizer = cls(int(payload["max_vocab"]))
        tokenizer.token_to_id = {str(key): int(value) for key, value in payload["token_to_id"].items()}
        tokenizer.own_pc = {str(key): str(value) for key, value in payload["own_pc"].items()}
        tokenizer.domain_counts = {
            str(user): {str(domain): int(count) for domain, count in domains.items()}
            for user, domains in payload["domain_counts"].items()
        }
        tokenizer._fitted = True
        return tokenizer


def _training_rows(events: pd.DataFrame) -> pd.DataFrame:
    if "split" in events.columns:
        train = events[events["split"].eq("train")]
    else:
        train = events
    return train.copy()


def _most_frequent_pc(events: pd.DataFrame) -> dict[str, str]:
    result: dict[str, str] = {}
    for entity_id, group in events.groupby("entity_id", sort=True):
        counts = group["host"].astype(str).value_counts()
        result[str(entity_id)] = sorted(((int(count), str(host)) for host, count in counts.items()), key=lambda item: (-item[0], item[1]))[0][1]
    return result


def _domain_counts(events: pd.DataFrame) -> dict[str, dict[str, int]]:
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    web_rows = events[events["source"].astype(str).str.lower().eq("http")] if "source" in events else events.iloc[0:0]
    for row in web_rows.to_dict("records"):
        domain = _domain(row.get("attrs"))
        if domain:
            counts[str(row["entity_id"])][domain] += 1
    return {user: dict(sorted(values.items())) for user, values in sorted(counts.items())}


def _token_string(row: dict[str, Any], own_pc: dict[str, str], domain_counts: dict[str, dict[str, int]]) -> str:
    ts = pd.Timestamp(row["ts"])
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    is_weekend = ts.weekday() >= 5
    if is_weekend:
        time_bucket = "weekend"
    elif ts.hour < 8 or ts.hour >= 18:
        time_bucket = "after_hours"
    else:
        time_bucket = "work_hours"
    entity = str(row["entity_id"])
    pc_bucket = "own_pc" if str(row.get("host", "")) == own_pc.get(entity) else "other_pc"
    activity = str(row.get("activity", "unknown"))
    if str(row.get("source", "")).lower() == "http":
        domain = _domain(row.get("attrs"))
        count = domain_counts.get(entity, {}).get(domain, 0)
        activity = "web_new" if not domain or count == 0 else ("web_rare" if count == 1 else "web_known")
    return "|".join((activity, time_bucket, pc_bucket))


def _domain(attrs: object) -> str:
    if not attrs:
        return ""
    try:
        payload = json.loads(str(attrs))
        if isinstance(payload, dict) and payload.get("domain"):
            return str(payload["domain"]).lower()
    except (TypeError, json.JSONDecodeError):
        pass
    parsed = urlparse(str(attrs))
    return (parsed.hostname or "").lower()


TokenizerImpl = BehaviorTokenizer

