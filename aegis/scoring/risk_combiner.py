"""Risk combination for independently ranked behavioural signals."""

from __future__ import annotations

import math

from aegis.core.interfaces import RiskCombiner as RiskCombinerInterface
from aegis.core.registry import Registry


class MeanRiskCombiner(RiskCombinerInterface):
    """Average two normalized anomaly ranks; output is a triage score, not probability."""

    def combine(self, seq_score: float, if_score: float) -> float:
        values = (float(seq_score), float(if_score))
        if any(not math.isfinite(value) or value < 0 or value > 1 for value in values):
            raise ValueError("RiskCombiner inputs must be finite normalized scores in [0, 1]")
        return sum(values) / 2


RISK_COMBINERS = Registry()
RISK_COMBINERS.register("mean_normalized", MeanRiskCombiner)

