"""Plugin interfaces for the AEGIS pipeline."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Mapping, Sequence


class DatasetAdapter(ABC):
    """Load canonical events and labels from a dataset."""

    @abstractmethod
    def load_events(self) -> Any:
        """Return events using the canonical event schema."""

    @abstractmethod
    def load_labels(self) -> Any:
        """Return labels using the canonical labels schema."""


class Tokenizer(ABC):
    """Convert ordered events into contract-compliant tokens."""

    @abstractmethod
    def fit(self, events: Any) -> None:
        """Fit vocabulary or statistics using training events only."""

    @abstractmethod
    def transform(self, events: Any) -> Any:
        """Transform events into tokens."""


class SequenceModel(ABC):
    """Model next-token or sequence behaviour."""

    @abstractmethod
    def fit(self, tokens: Any) -> None:
        """Fit the sequence model on training tokens only."""

    @abstractmethod
    def predict_next(self, sequence: Sequence[int]) -> Mapping[int, float]:
        """Return token probabilities for the next position."""


class AnomalyScorer(ABC):
    """Score event or entity behaviour without asserting guilt."""

    @abstractmethod
    def fit(self, features: Any) -> None:
        """Fit the scorer on training features only."""

    @abstractmethod
    def score(self, features: Any) -> Any:
        """Return behaviour scores."""


class RiskCombiner(ABC):
    """Combine behaviour signals into a triage risk score."""

    @abstractmethod
    def combine(self, seq_score: float, if_score: float) -> float:
        """Combine component scores into one risk score."""


class EvidenceBuilder(ABC):
    """Build human-readable evidence for analyst review."""

    @abstractmethod
    def build(self, entity_id: str, scores: Any, forecasts: Any) -> Mapping[str, Any]:
        """Return evidence while preserving uncertainty and provenance."""

