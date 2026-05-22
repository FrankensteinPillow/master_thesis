"""Monte Carlo evaluation of a history-conditioned policy."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO

from config import EvaluationSettings
from data.splits import SplitArrays
from envs.history import BribeBanditWithHistoryEnv
from evaluation.metrics import action_to_raw_bribe, postprocess_bribe


@dataclass(frozen=True)
class MonteCarloSummary:
    """Mean / std of a scalar metric across Monte-Carlo runs."""

    label: str
    mean_profit: float
    std_profit: float
    mean_hit_rate: float
    std_hit_rate: float
    upper_bound: float

    @property
    def profit_captured_pct(self) -> float:
        if self.upper_bound <= 0:
            return float("nan")
        return 100.0 * self.mean_profit / self.upper_bound

    def as_dict(self) -> dict[str, float | str]:
        return {
            "label": self.label,
            "mean_profit": self.mean_profit,
            "std_profit": self.std_profit,
            "mean_hit_rate": self.mean_hit_rate,
            "std_hit_rate": self.std_hit_rate,
            "upper_bound": self.upper_bound,
            "profit_captured_pct": self.profit_captured_pct,
        }


@dataclass(frozen=True)
class HistoryEvaluationReport:
    v1: MonteCarloSummary
    v2: MonteCarloSummary
    mevx: MonteCarloSummary

    def summaries(self) -> list[MonteCarloSummary]:
        return [self.v1, self.v2, self.mevx]

    def as_dict(self) -> dict[str, dict[str, float | str]]:
        return {
            "v1": self.v1.as_dict(),
            "v2": self.v2.as_dict(),
            "mevx": self.mevx.as_dict(),
        }


logger: logging.Logger = logging.getLogger(__name__)


def evaluate_history_policy_mc(
    *,
    model: PPO,
    env_test: BribeBanditWithHistoryEnv,
    test_arrays: SplitArrays,
    df_test_index: pd.Index,
    df_full: pd.DataFrame,
    evaluation: EvaluationSettings,
) -> HistoryEvaluationReport:
    """Replay the policy over the test split ``mc_n_runs`` times with different
    history-sampling seeds, then aggregate mean / std across runs.
    """

    n_examples: int = len(test_arrays.mevs)
    assert all(
        len(column) == n_examples
        for column in (
            test_arrays.win_bribe,
            test_arrays.win_bribe_v2,
            test_arrays.win_bribe_mevx,
            test_arrays.is_mevx,
        )
    )

    upper_bound_v1: float = float(
        np.sum(test_arrays.mevs * (1.0 - test_arrays.win_bribe))
    )
    upper_bound_v2: float = float(
        np.sum(test_arrays.mevs * (1.0 - test_arrays.win_bribe_v2))
    )
    upper_bound_mevx: float = float(df_full.loc[df_test_index, "mevx_profit"].sum())

    mevx_mask: np.ndarray = test_arrays.is_mevx.astype(bool)

    profit_runs_v1: list[float] = []
    hit_runs_v1: list[float] = []
    profit_runs_v2: list[float] = []
    hit_runs_v2: list[float] = []
    profit_runs_mevx: list[float] = []
    hit_runs_mevx: list[float] = []

    for run_index in range(evaluation.mc_n_runs):
        env_test.random_generator = np.random.default_rng(
            evaluation.mc_hist_seed_base + run_index
        )
        if evaluation.mc_sample_actions:
            np.random.seed(evaluation.mc_hist_seed_base + run_index)
            torch.manual_seed(evaluation.mc_hist_seed_base + run_index)

        rewards_v1: np.ndarray = np.zeros(n_examples, dtype=np.float32)
        hits_v1: np.ndarray = np.zeros(n_examples, dtype=np.float32)
        rewards_v2: np.ndarray = np.zeros(n_examples, dtype=np.float32)
        hits_v2: np.ndarray = np.zeros(n_examples, dtype=np.float32)
        rewards_mevx: np.ndarray = np.zeros(n_examples, dtype=np.float32)
        hits_mevx: np.ndarray = np.zeros(n_examples, dtype=np.float32)

        for example_index in range(n_examples):
            observation: np.ndarray = env_test.build_observation(example_index)
            action, _ = model.predict(
                observation, deterministic=not evaluation.mc_sample_actions
            )
            bribe: float = postprocess_bribe(
                raw_bribe=action_to_raw_bribe(action),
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

        profit_runs_v1.append(float(rewards_v1.sum()))
        hit_runs_v1.append(float(hits_v1.mean()))
        profit_runs_v2.append(float(rewards_v2.sum()))
        hit_runs_v2.append(float(hits_v2.mean()))
        profit_runs_mevx.append(float(rewards_mevx[mevx_mask].sum()))
        hit_runs_mevx.append(
            float(hits_mevx[mevx_mask].mean()) if mevx_mask.any() else float("nan")
        )

    summary_v1: MonteCarloSummary = _aggregate_runs(
        label="v1 (threshold = WIN_BRIBE)",
        profit_runs=profit_runs_v1,
        hit_runs=hit_runs_v1,
        upper_bound=upper_bound_v1,
    )
    summary_v2: MonteCarloSummary = _aggregate_runs(
        label="v2 (threshold = WIN_BRIBE_v2)",
        profit_runs=profit_runs_v2,
        hit_runs=hit_runs_v2,
        upper_bound=upper_bound_v2,
    )
    summary_mevx: MonteCarloSummary = _aggregate_runs(
        label="MEVx subset (vs realized UB)",
        profit_runs=profit_runs_mevx,
        hit_runs=hit_runs_mevx,
        upper_bound=upper_bound_mevx,
    )

    for summary in (summary_v1, summary_v2, summary_mevx):
        _log_mc_summary(summary)

    return HistoryEvaluationReport(v1=summary_v1, v2=summary_v2, mevx=summary_mevx)


def _aggregate_runs(
    *,
    label: str,
    profit_runs: list[float],
    hit_runs: list[float],
    upper_bound: float,
) -> MonteCarloSummary:
    profit_array: np.ndarray = np.asarray(profit_runs, dtype=np.float64)
    hit_array: np.ndarray = np.asarray(hit_runs, dtype=np.float64)

    if profit_array.size > 1:
        mean_profit: float = float(profit_array.mean())
        std_profit: float = float(profit_array.std(ddof=1))
    else:
        mean_profit = float(profit_array.mean())
        std_profit = 0.0

    if hit_array.size > 1:
        mean_hit: float = float(hit_array.mean())
        std_hit: float = float(hit_array.std(ddof=1))
    else:
        mean_hit = float(hit_array.mean())
        std_hit = 0.0

    return MonteCarloSummary(
        label=label,
        mean_profit=mean_profit,
        std_profit=std_profit,
        mean_hit_rate=mean_hit,
        std_hit_rate=std_hit,
        upper_bound=upper_bound,
    )


def _log_mc_summary(summary: MonteCarloSummary) -> None:
    logger.info("[%s]", summary.label)
    logger.info("  Sum profit: %.2f ± %.2f", summary.mean_profit, summary.std_profit)
    logger.info(
        "  Hit rate:   %.2f%% ± %.2f%%",
        summary.mean_hit_rate * 100.0,
        summary.std_hit_rate * 100.0,
    )
    logger.info(
        "  Capture:    %.2f%% of UB (UB=%.2f)",
        summary.profit_captured_pct,
        summary.upper_bound,
    )
