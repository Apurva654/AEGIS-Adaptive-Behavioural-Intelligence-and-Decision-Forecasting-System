"""Tests for split-aware behavioural tokenization and windows."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from aegis.tokens.pipeline import build_tokens
from aegis.tokens.split import SplitConfig, assign_splits
from aegis.tokens.tokenizer import BehaviorTokenizer
from aegis.tokens.windows import make_windows


def _events() -> pd.DataFrame:
    rows = []
    timestamps = pd.date_range("2025-01-01 09:00", periods=12, freq="2h", tz="UTC")
    for index, timestamp in enumerate(timestamps):
        rows.append({
            "ts": timestamp,
            "entity_id": "u1",
            "source": "http" if index in {0, 1, 5, 9} else "logon",
            "host": "PC-A" if index < 6 else "PC-B",
            "activity": "Logon",
            "attrs": json.dumps({"domain": "known.example" if index < 2 else f"new-{index}.example"}),
            "dataset": "SIMULATED",
        })
    return pd.DataFrame(rows)


def _split_config() -> SplitConfig:
    return SplitConfig(pd.Timestamp("2025-01-01 14:00", tz="UTC"), pd.Timestamp("2025-01-01 22:00", tz="UTC"), pd.Timedelta(0))


def test_time_split_is_strictly_chronological() -> None:
    split = assign_splits(_events(), _split_config())
    train_max = split.loc[split["split"] == "train", "ts"].max()
    validation_min = split.loc[split["split"] == "validation", "ts"].min()
    test_min = split.loc[split["split"] == "test", "ts"].min()
    assert train_max < validation_min < test_min


def test_tokenizer_fits_only_training_rows_and_marks_new_domains() -> None:
    split = assign_splits(_events(), _split_config())
    tokenizer = BehaviorTokenizer(max_vocab=32)
    tokenizer.fit(split[split["split"] == "train"])
    tokens = tokenizer.transform(split)
    assert tokenizer.own_pc["u1"] == "PC-A"
    heldout = tokens[tokens["split"] == "test"]
    assert (heldout["token_str"].str.startswith("web_new|")).any()
    assert "new-9.example" not in tokenizer.domain_counts.get("u1", {})


def test_windows_never_cross_split_boundaries() -> None:
    tokens = pd.DataFrame({
        "ts": pd.date_range("2025-01-01", periods=8, freq="h", tz="UTC"),
        "entity_id": ["u1"] * 8,
        "token_id": list(range(8)),
        "token_str": [str(index) for index in range(8)],
        "gap_seconds": [3600.0] * 8,
        "split": ["train"] * 4 + ["validation"] * 2 + ["test"] * 2,
    })
    batch = make_windows(tokens, window_size=2)
    assert len(batch.targets) == 2
    assert set(batch.splits) == {"train"}


def test_vocab_round_trip_and_pipeline_determinism(tmp_path: Path) -> None:
    split = assign_splits(_events(), _split_config())
    tokenizer = BehaviorTokenizer(max_vocab=32)
    tokenizer.fit(split[split["split"] == "train"])
    path = tokenizer.save_vocab(tmp_path / "vocab.json", dataset="SIMULATED")
    loaded = BehaviorTokenizer.load_vocab(path)
    pd.testing.assert_frame_equal(tokenizer.transform(split), loaded.transform(split))

    first = build_tokens(_events(), config_path="configs/default.yaml", output_path=tmp_path / "one.parquet", vocab_path=tmp_path / "one.json")
    second = build_tokens(_events(), config_path="configs/default.yaml", output_path=tmp_path / "two.parquet", vocab_path=tmp_path / "two.json")
    pd.testing.assert_frame_equal(first, second)
    assert (tmp_path / "one.json").read_bytes() == (tmp_path / "two.json").read_bytes()


def test_tokenizer_source_does_not_import_labels() -> None:
    source = Path("aegis/tokens/tokenizer.py").read_text(encoding="utf-8")
    assert "import labels" not in source
    assert "from aegis.evaluation" not in source

