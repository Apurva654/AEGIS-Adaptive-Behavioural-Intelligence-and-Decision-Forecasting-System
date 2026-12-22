"""Train the B1 baselines on train tokens and write canonical artifacts."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from aegis.core.config import load_config
from aegis.models.frequency_models import FrequencyModel
from aegis.models.markov_models import MarkovModel
from aegis.scoring.event_surprise import score_events_and_forecast, write_parquet_artifact


def run_b1(
    tokens_path: str | Path = "artifacts/tokens.parquet",
    config_path: str | Path = "configs/default.yaml",
    output_dir: str | Path = "artifacts",
    scoring_model: str = "markov_order_2",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit four sequence baselines, persist model JSON, score and forecast tokens."""
    config = load_config(config_path).raw
    tokens_file = Path(tokens_path)
    tokens = pd.read_parquet(tokens_file)
    dataset_bytes = (pq.read_schema(tokens_file).metadata or {}).get(b"dataset", b"unknown")
    dataset = dataset_bytes.decode("utf-8")
    smoothing = float(config.get("model", {}).get("sequence", {}).get("smoothing", 0.1))
    models = {
        "global_frequency": FrequencyModel(smoothing, per_entity=False),
        "per_entity_frequency": FrequencyModel(smoothing, per_entity=True),
        "markov_order_1": MarkovModel(order=1, smoothing=smoothing),
        "markov_order_2": MarkovModel(order=2, smoothing=smoothing),
    }
    output = Path(output_dir)
    model_dir = output / "models"
    for name, model in models.items():
        model.fit(tokens)
        model.save(model_dir / f"{name}.json", dataset=dataset)
    if scoring_model not in models:
        raise ValueError(f"Unknown scoring model {scoring_model!r}; choose from {sorted(models)}")
    token_strings = dict(zip(tokens["token_id"].astype(int), tokens["token_str"].astype(str)))
    scores, forecasts = score_events_and_forecast(models[scoring_model], tokens, token_strings, top_k=3)
    write_parquet_artifact(scores, output / "scores_event.parquet", dataset)
    write_parquet_artifact(forecasts, output / "forecasts.parquet", dataset)
    return scores, forecasts


if __name__ == "__main__":
    event_scores, forecast_rows = run_b1()
    print(f"Wrote {len(event_scores)} event scores and {len(forecast_rows)} forecast rows")
