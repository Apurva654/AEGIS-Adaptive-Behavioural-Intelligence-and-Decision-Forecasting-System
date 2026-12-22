"""Entity-isolated first- and second-order add-k Markov models."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Sequence
import json

import pandas as pd

from aegis.core.interfaces import SequenceModel
from aegis.models.frequency_models import FrequencyModel, _training_tokens, _write_json


class MarkovModel(SequenceModel):
    """Markov next-token model. Context counts are always split by entity."""

    def __init__(self, order: int = 1, smoothing: float = 0.1) -> None:
        if order not in (1, 2):
            raise ValueError("order must be 1 or 2")
        if smoothing <= 0:
            raise ValueError("smoothing must be positive")
        self.order = order
        self.smoothing = float(smoothing)
        self.vocabulary: tuple[int, ...] = ()
        self.transitions: dict[str, dict[tuple[int, ...], Counter[int]]] = defaultdict(lambda: defaultdict(Counter))
        self.global_transitions: dict[tuple[int, ...], Counter[int]] = defaultdict(Counter)
        self.frequency = FrequencyModel(smoothing=smoothing, per_entity=True)
        self._fitted = False

    def fit(self, tokens: pd.DataFrame) -> None:
        rows = _training_tokens(tokens).sort_values(["entity_id", "ts"], kind="mergesort")
        if rows.empty:
            raise ValueError("Cannot fit Markov model without training tokens")
        self.frequency.fit(rows)
        self.vocabulary = self.frequency.vocabulary
        self.transitions.clear()
        self.global_transitions.clear()
        for entity, group in rows.groupby("entity_id", sort=True):
            values = [self._known(int(x)) for x in group["token_id"]]
            for index in range(1, len(values)):
                target = values[index]
                for context_order in range(1, min(self.order, index) + 1):
                    context = tuple(values[index - context_order:index])
                    self.transitions[str(entity)][context][target] += 1
                    self.global_transitions[context][target] += 1
        self._fitted = True

    def predict_next(self, sequence: Sequence[int]) -> dict[int, float]:
        """Interface-compatible pooled transition prediction with frequency fallback."""
        self._check_fitted()
        context = self._context(sequence)
        counts = self.global_transitions.get(context)
        return self._distribution(counts) if counts else self.frequency.predict_next(sequence)

    def predict_next_for_entity(self, sequence: Sequence[int], entity_id: str) -> dict[int, float]:
        """Use exact-order entity transitions, then lower-order entity/global frequency."""
        self._check_fitted()
        entity = str(entity_id)
        context = self._context(sequence)
        counts = self.transitions.get(entity, {}).get(context)
        if counts:
            return self._distribution(counts)
        if self.order == 2 and len(sequence) >= 1:
            first_order_context = (self._known(int(sequence[-1])),)
            counts = self.transitions.get(entity, {}).get(first_order_context)
            if counts:
                return self._distribution(counts)
        return self.frequency.predict_next_for_entity(sequence, entity)

    def save(self, path: str | Path, dataset: str) -> Path:
        self._check_fitted()
        payload = {
            "dataset": dataset,
            "model": f"markov_order_{self.order}",
            "config": {"order": self.order, "smoothing": self.smoothing, "entity_isolated": True},
            "vocabulary": list(self.vocabulary),
            "transitions": {
                entity: {",".join(map(str, context)): {str(k): v for k, v in sorted(counts.items())}
                         for context, counts in sorted(contexts.items())}
                for entity, contexts in sorted(self.transitions.items())
            },
        }
        return _write_json(path, payload)

    def _known(self, token: int) -> int:
        return token if token in self.vocabulary else (0 if 0 in self.vocabulary else self.vocabulary[0])

    def _context(self, sequence: Sequence[int]) -> tuple[int, ...]:
        if len(sequence) < self.order:
            return ()
        return tuple(self._known(int(x)) for x in sequence[-self.order:])

    def _distribution(self, counts: Counter[int]) -> dict[int, float]:
        denominator = sum(counts.values()) + self.smoothing * len(self.vocabulary)
        return {token: (counts.get(token, 0) + self.smoothing) / denominator for token in self.vocabulary}

    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("Model must be fitted before prediction")
