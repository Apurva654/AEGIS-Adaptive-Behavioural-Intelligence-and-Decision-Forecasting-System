"""Tokenization pipeline for canonical events."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from aegis.core.config import load_config
from aegis.tokens.split import assign_splits, split_config_from_mapping
from aegis.tokens.tokenizer import BehaviorTokenizer


def build_tokens(
    events: pd.DataFrame,
    config_path: str | Path = "configs/default.yaml",
    output_path: str | Path = "artifacts/tokens.parquet",
    vocab_path: str | Path = "artifacts/models/vocab.json",
) -> pd.DataFrame:
    """Split events, fit on training only, write tokens and vocabulary."""
    config = load_config(config_path).raw
    split_events = assign_splits(events, split_config_from_mapping(config))
    tokenizer = BehaviorTokenizer(max_vocab=int(config.get("tokenizer", {}).get("max_vocab", 256)))
    tokenizer.fit(split_events[split_events["split"].eq("train")])
    tokens = tokenizer.transform(split_events)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    dataset = str(events["dataset"].dropna().iloc[0]) if "dataset" in events and not events["dataset"].dropna().empty else "unknown"
    _write_parquet(tokens, output, dataset)
    tokenizer.save_vocab(vocab_path, dataset=dataset)
    return tokens


def _write_parquet(frame: pd.DataFrame, path: Path, dataset: str) -> None:
    table = pa.Table.from_pandas(frame, preserve_index=False)
    metadata = dict(table.schema.metadata or {})
    metadata[b"dataset"] = dataset.encode("utf-8")
    pq.write_table(table.replace_schema_metadata(metadata), path)

