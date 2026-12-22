"""Smoothed global and per-entity next-token frequency baselines."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Sequence
import json

import pandas as pd

from aegis.core.interfaces import SequenceModel


class FrequencyModel(SequenceModel):
    """Global or per-entity add-k frequency model over the training vocabulary."""

    def __init__(self, smoothing: float = 0.1, per_entity: bool = False) -> None:
        if smoothing <= 0:
            raise ValueError("smoothing must be positive")
        self.smoothing = float(smoothing)
        self.per_entity = per_entity
        self.global_counts: Counter[int] = Counter()
        self.entity_counts: dict[str, Counter[int]] = defaultdict(Counter)
        self.vocabulary: tuple[int, ...] = ()
        self._fitted = False

    def fit(self, tokens: pd.DataFrame) -> None:
        rows = _training_tokens(tokens)
        if rows.empty:
            raise ValueError("Cannot fit frequency model without training tokens")
        self.global_counts.clear()
        self.entity_counts.clear()
        for entity, token in rows[["entity_id", "token_id"]].itertuples(index=False, name=None):
            token_id = int(token)
            self.global_counts[token_id] += 1
            self.entity_counts[str(entity)][token_id] += 1
        self.vocabulary = tuple(sorted(self.global_counts))
        self._fitted = True

    def predict_next(self, sequence: Sequence[int]) -> dict[int, float]:
        self._check_fitted()
        return _distribution(self.global_counts, self.vocabulary, self.smoothing)

    def predict_next_for_entity(self, sequence: Sequence[int], entity_id: str) -> dict[int, float]:
        """Predict from entity counts, falling back to global counts for new entities."""
        self._check_fitted()
        counts = self.entity_counts.get(str(entity_id)) if self.per_entity else None
        return _distribution(counts or self.global_counts, self.vocabulary, self.smoothing)

    def save(self, path: str | Path, dataset: str, model_name: str | None = None) -> Path:
        self._check_fitted()
        payload = {
            "dataset": dataset,
            "model": model_name or ("per_entity_frequency" if self.per_entity else "global_frequency"),
            "config": {"smoothing": self.smoothing, "per_entity": self.per_entity},
            "vocabulary": list(self.vocabulary),
            "global_counts": {str(k): v for k, v in sorted(self.global_counts.items())},
            "entity_counts": {e: {str(k): v for k, v in sorted(c.items())} for e, c in sorted(self.entity_counts.items())},
        }
        return _write_json(path, payload)

    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("Model must be fitted before prediction")


def _training_tokens(tokens: pd.DataFrame) -> pd.DataFrame:
    required = {"entity_id", "token_id", "split"}
    missing = required - set(tokens.columns)
    if missing:
        raise ValueError(f"Tokens missing model columns: {sorted(missing)}")
    return tokens.loc[tokens["split"].eq("train")].copy()


def _distribution(counts: Counter[int] | None, vocabulary: tuple[int, ...], smoothing: float) -> dict[int, float]:
    denominator = sum(counts.values()) + smoothing * len(vocabulary)
    return {token: (counts.get(token, 0) + smoothing) / denominator for token in vocabulary}


def _write_json(path: str | Path, payload: dict) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return output
