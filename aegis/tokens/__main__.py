"""Command-line entry point for tokenizing adapter events."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from aegis.tokens.pipeline import build_tokens


def main() -> None:
    """Read Parquet events and write tokens plus the fitted vocabulary."""
    parser = argparse.ArgumentParser(description="Build AEGIS tokens from canonical events")
    parser.add_argument("--events", default="artifacts/events.parquet")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--output", default="artifacts/tokens.parquet")
    parser.add_argument("--vocab", default="artifacts/models/vocab.json")
    args = parser.parse_args()
    events = pd.read_parquet(args.events)
    result = build_tokens(events, args.config, args.output, args.vocab)
    print(f"Wrote {len(result)} token rows to {Path(args.output)}")


if __name__ == "__main__":
    main()

