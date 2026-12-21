"""Command-line entry point for AEGIS evaluation."""

from __future__ import annotations

import argparse

from aegis.evaluation.evaluate import evaluate_artifacts


def main() -> None:
    """Evaluate artifact paths and write results.json."""
    parser = argparse.ArgumentParser(description="Evaluate AEGIS score and forecast artifacts")
    parser.add_argument("--scores-day", default="artifacts/scores_day.parquet")
    parser.add_argument("--scores-event", default="artifacts/scores_event.parquet")
    parser.add_argument("--forecasts", default="artifacts/forecasts.parquet")
    parser.add_argument("--labels", default="artifacts/labels.parquet")
    parser.add_argument("--output", default="artifacts/results.json")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    result = evaluate_artifacts(args.scores_day, args.scores_event, args.forecasts, args.labels, args.output, args.config)
    print(f"Wrote evaluation results to {args.output}; strategies={len(result['strategies'])}")


if __name__ == "__main__":
    main()

