"""Simple non-learned baselines evaluated on the history environment."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from config import EvaluationSettings
from data.splits import SplitArrays
from envs.history import BribeBanditWithHistoryEnv
from evaluation.metrics import postprocess_bribe

BaselineMode = Literal["const", "hist_max", "hist_pctl"]


@dataclass(frozen=True)
class BaselineStrategy:
    """Configuration for one non-learned strategy."""

    name: str
    mode: BaselineMode
    delta: float = 0.0
    quantile: float = 0.9
    fallback: float = 0.10


@dataclass(frozen=True)
class BaselineResult:
    """Aggregated metrics produced by one baseline on all three thresholds."""

    name: str
    sum_v1: float
    hit_v1: float
    upper_bound_v1: float
    sum_v2: float
    hit_v2: float
    upper_bound_v2: float
    sum_mevx: float
    hit_mevx: float
    upper_bound_mevx: float

    @staticmethod
    def _pct(value: float, upper_bound: float) -> float:
        if not np.isfinite(upper_bound) or upper_bound <= 0:
            return float("nan")
        return 100.0 * value / upper_bound

    def as_dict(self) -> dict[str, float | str]:
        return {
            "name": self.name,
            "sum_v1": self.sum_v1,
            "hit_v1": self.hit_v1,
            "upper_bound_v1": self.upper_bound_v1,
            "capture_v1_pct": self._pct(self.sum_v1, self.upper_bound_v1),
            "sum_v2": self.sum_v2,
            "hit_v2": self.hit_v2,
            "upper_bound_v2": self.upper_bound_v2,
            "capture_v2_pct": self._pct(self.sum_v2, self.upper_bound_v2),
            "sum_mevx": self.sum_mevx,
            "hit_mevx": self.hit_mevx,
            "upper_bound_mevx": self.upper_bound_mevx,
            "capture_mevx_pct": self._pct(self.sum_mevx, self.upper_bound_mevx),
        }


logger: logging.Logger = logging.getLogger(__name__)

DEFAULT_BASELINE_STRATEGIES: list[BaselineStrategy] = [
    BaselineStrategy(name="CONST_0.93", mode="const", delta=0.93),
    BaselineStrategy(name="HIST_MAX+0.02", mode="hist_max", delta=0.02),
    BaselineStrategy(name="HIST_P90+0.01", mode="hist_pctl", delta=0.01, quantile=0.90),
]


def baseline_bribe_from_history(
    *,
    observation_vector: np.ndarray,
    history_model: int,
    strategy: BaselineStrategy,
) -> float:
    """Compute one baseline bribe from the last ``history_model`` slots of the obs.

    The last ``history_model`` entries of ``observation_vector`` are win-bribe
    history values with zero-padding for missing entries.
    """

    history: np.ndarray = observation_vector[-history_model:]
    non_padded: np.ndarray = history[history > 0]

    if strategy.mode == "const":
        return float(strategy.delta)
    if strategy.mode == "hist_max":
        base: float = (
            float(non_padded.max()) if non_padded.size > 0 else strategy.fallback
        )
        return base + float(strategy.delta)
    if strategy.mode == "hist_pctl":
        quantile: float = float(np.clip(strategy.quantile, 0.0, 1.0))
        base = (
            float(np.quantile(non_padded, quantile))
            if non_padded.size > 0
            else strategy.fallback
        )
        return base + float(strategy.delta)
    raise ValueError(f"Unknown baseline mode: {strategy.mode}")


def evaluate_default_player(
    *,
    env_test: BribeBanditWithHistoryEnv,
    test_arrays: SplitArrays,
    df_test_index: pd.Index,
    df_full: pd.DataFrame,
    evaluation: EvaluationSettings,
    strategies: list[BaselineStrategy] | None = None,
) -> list[BaselineResult]:
    """Evaluate a list of rule-based strategies on the held-out set."""

    strategy_list: list[BaselineStrategy] = (
        strategies if strategies is not None else DEFAULT_BASELINE_STRATEGIES
    )
    n_examples: int = len(test_arrays.mevs)
    mevx_mask: np.ndarray = test_arrays.is_mevx.astype(bool)

    env_test.random_generator = np.random.default_rng(evaluation.mc_hist_seed_base)

    upper_bound_v1: float = float(
        np.sum(test_arrays.mevs * (1.0 - test_arrays.win_bribe))
    )
    upper_bound_v2: float = float(
        np.sum(test_arrays.mevs * (1.0 - test_arrays.win_bribe_v2))
    )
    upper_bound_mevx: float = float(df_full.loc[df_test_index, "mevx_profit"].sum())

    results: list[BaselineResult] = []
    for strategy in strategy_list:
        rewards_v1: np.ndarray = np.zeros(n_examples, dtype=np.float32)
        hits_v1: np.ndarray = np.zeros(n_examples, dtype=np.float32)
        rewards_v2: np.ndarray = np.zeros(n_examples, dtype=np.float32)
        hits_v2: np.ndarray = np.zeros(n_examples, dtype=np.float32)
        rewards_mevx: np.ndarray = np.zeros(n_examples, dtype=np.float32)
        hits_mevx: np.ndarray = np.zeros(n_examples, dtype=np.float32)

        for example_index in range(n_examples):
            observation: np.ndarray = env_test.build_observation(example_index)
            raw_bribe: float = baseline_bribe_from_history(
                observation_vector=observation,
                history_model=env_test.history_model,
                strategy=strategy,
            )
            bribe: float = postprocess_bribe(
                raw_bribe=raw_bribe,
                post_shift=evaluation.post_shift,
                post_cap=evaluation.post_cap,
            )
            bribe = float(np.clip(bribe, env_test.bribe_min, env_test.bribe_max))

            mev: float = float(test_arrays.mevs[example_index])
            reward: float = mev * (1.0 - bribe)

            threshold_v1: float = float(test_arrays.win_bribe[example_index])
            threshold_v2: float = float(test_arrays.win_bribe_v2[example_index])
            threshold_mevx: float = float(test_arrays.win_bribe_mevx[example_index])

            if bribe > threshold_v1:
                rewards_v1[example_index] = reward
                hits_v1[example_index] = float(bribe < evaluation.hit_cap)
            if bribe > threshold_v2:
                rewards_v2[example_index] = reward
                hits_v2[example_index] = float(bribe < evaluation.hit_cap)
            if bribe > threshold_mevx:
                rewards_mevx[example_index] = reward
                hits_mevx[example_index] = float(bribe < evaluation.hit_cap)

        result = BaselineResult(
            name=strategy.name,
            sum_v1=float(rewards_v1.sum()),
            hit_v1=float(hits_v1.mean()),
            upper_bound_v1=upper_bound_v1,
            sum_v2=float(rewards_v2.sum()),
            hit_v2=float(hits_v2.mean()),
            upper_bound_v2=upper_bound_v2,
            sum_mevx=float(rewards_mevx[mevx_mask].sum()),
            hit_mevx=(
                float(hits_mevx[mevx_mask].mean()) if mevx_mask.any() else float("nan")
            ),
            upper_bound_mevx=upper_bound_mevx,
        )
        results.append(result)
        _log_baseline_result(result)

    return results


def _log_baseline_result(result: BaselineResult) -> None:
    dictionary: dict[str, float | str] = result.as_dict()
    logger.info("[Baseline: %s]", result.name)
    logger.info(
        "  v1  | Sum: %.2f | UB: %.2f | Capture: %.2f%% | Hit: %.2f%%",
        dictionary["sum_v1"],
        dictionary["upper_bound_v1"],
        dictionary["capture_v1_pct"],
        result.hit_v1 * 100.0,
    )
    logger.info(
        "  v2  | Sum: %.2f | UB: %.2f | Capture: %.2f%% | Hit: %.2f%%",
        dictionary["sum_v2"],
        dictionary["upper_bound_v2"],
        dictionary["capture_v2_pct"],
        result.hit_v2 * 100.0,
    )
    logger.info(
        "  MEVx| Sum: %.2f | UB: %.2f | Capture: %.2f%% | Hit: %.2f%%",
        dictionary["sum_mevx"],
        dictionary["upper_bound_mevx"],
        dictionary["capture_mevx_pct"],
        result.hit_mevx * 100.0,
    )
