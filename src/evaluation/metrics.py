"""Metric primitives and post-processing helpers shared across evaluators."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class EvaluationSummary:
    """Aggregated metrics for a single threshold variant (v1 / v2 / MEVx)."""

    label: str
    custom_payoff_sum: float
    upper_bound: float
    hit_rate: float

    @property
    def profit_captured_pct(self) -> float:
        if self.upper_bound <= 0:
            return float("nan")
        return 100.0 * self.custom_payoff_sum / self.upper_bound

    def as_dict(self) -> dict[str, float | str]:
        return {
            "label": self.label,
            "custom_payoff_sum": self.custom_payoff_sum,
            "upper_bound": self.upper_bound,
            "hit_rate": self.hit_rate,
            "profit_captured_pct": self.profit_captured_pct,
        }


logger: logging.Logger = logging.getLogger(__name__)


def postprocess_bribe(raw_bribe: float, post_shift: float, post_cap: float) -> float:
    """Apply the notebook's post-processing: shift small bids up, clip the top."""

    processed: float = float(raw_bribe)
    if processed < 0.9:
        processed += float(post_shift)
    if processed > float(post_cap):
        processed = float(post_cap)
    return float(np.clip(processed, 0.0, 1.0))


def action_to_raw_bribe(action: np.ndarray) -> float:
    """Convert a policy action vector to the raw bribe fraction.

    Mirrors the env's ``action_to_bribe`` semantics without needing an env
    handle: 1D actions are interpreted as the bribe directly, 2D actions
    (used when the environment's ``learnable_shift`` is enabled) are summed
    element-wise into ``bribe = raw + shift``.
    """

    flat: np.ndarray = np.asarray(action).reshape(-1)
    if flat.size == 1:
        return float(flat[0])
    if flat.size >= 2:
        return float(flat[0]) + float(flat[1])
    raise ValueError(f"Unexpected action shape: {action!r}")


def log_summary(summary: EvaluationSummary) -> None:
    logger.info("[%s]", summary.label)
    logger.info("  Custom payoff sum: %.2f", summary.custom_payoff_sum)
    logger.info("  Upper bound:       %.2f", summary.upper_bound)
    logger.info("  Hit rate:          %.2f%%", summary.hit_rate * 100.0)
    logger.info("  Profit captured:   %.2f%%", summary.profit_captured_pct)
