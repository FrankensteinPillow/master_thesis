"""Single-pass evaluation of a stateless PPO policy on the test split."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from stable_baselines3 import PPO

from config import EvaluationSettings
from data.splits import SplitArrays
from evaluation.metrics import (
    EvaluationSummary,
    action_to_raw_bribe,
    log_summary,
    postprocess_bribe,
)


@dataclass(frozen=True)
class StatelessEvaluationReport:
    """Collection of per-threshold evaluation summaries."""

    v1: EvaluationSummary
    v2: EvaluationSummary
    mevx_vs_realized: EvaluationSummary
    mevx_vs_market: EvaluationSummary

    def summaries(self) -> list[EvaluationSummary]:
        return [self.v1, self.v2, self.mevx_vs_realized, self.mevx_vs_market]

    def as_dict(self) -> dict[str, dict[str, float | str]]:
        return {
            "v1": self.v1.as_dict(),
            "v2": self.v2.as_dict(),
            "mevx_vs_realized": self.mevx_vs_realized.as_dict(),
            "mevx_vs_market": self.mevx_vs_market.as_dict(),
        }


logger: logging.Logger = logging.getLogger(__name__)


def evaluate_stateless_policy(
    *,
    model: PPO,
    test_arrays: SplitArrays,
    df_test_index: pd.Index,
    df_full: pd.DataFrame,
    evaluation: EvaluationSettings,
) -> StatelessEvaluationReport:
    """Replay the stateless model on every test example and aggregate metrics."""

    n_examples: int = len(test_arrays.states)
    rewards_v1: np.ndarray = np.zeros(n_examples, dtype=np.float32)
    hits_v1: np.ndarray = np.zeros(n_examples, dtype=np.float32)
    rewards_v2: np.ndarray = np.zeros(n_examples, dtype=np.float32)
    hits_v2: np.ndarray = np.zeros(n_examples, dtype=np.float32)
    rewards_mevx: np.ndarray = np.zeros(n_examples, dtype=np.float32)
    hits_mevx: np.ndarray = np.zeros(n_examples, dtype=np.float32)

    hit_cap: float = evaluation.hit_cap

    for example_index in range(n_examples):
        observation: np.ndarray = test_arrays.states[example_index]
        action, _ = model.predict(observation, deterministic=True)
        bribe: float = postprocess_bribe(
            raw_bribe=action_to_raw_bribe(action),
            post_shift=evaluation.post_shift,
            post_cap=evaluation.post_cap,
        )

        mev: float = float(test_arrays.mevs[example_index])
        reward: float = mev * (1.0 - bribe)

        threshold_v1: float = float(test_arrays.win_bribe[example_index])
        threshold_v2: float = float(test_arrays.win_bribe_v2[example_index])
        threshold_mevx: float = float(test_arrays.win_bribe_mevx[example_index])

        if bribe > threshold_v1:
            rewards_v1[example_index] = reward
            hits_v1[example_index] = float(bribe < hit_cap)
        if bribe > threshold_v2:
            rewards_v2[example_index] = reward
            hits_v2[example_index] = float(bribe < hit_cap)
        if bribe > threshold_mevx:
            rewards_mevx[example_index] = reward
            hits_mevx[example_index] = float(bribe < hit_cap)

    mevx_mask: np.ndarray = test_arrays.is_mevx.astype(bool)
    rewards_mevx_slice: np.ndarray = rewards_mevx[mevx_mask]
    hits_mevx_slice: np.ndarray = hits_mevx[mevx_mask]

    upper_bound_v1: float = float(
        np.sum(test_arrays.mevs * (1.0 - test_arrays.win_bribe))
    )
    upper_bound_v2: float = float(
        np.sum(test_arrays.mevs * (1.0 - test_arrays.win_bribe_v2))
    )
    upper_bound_mevx_realized: float = float(
        df_full.loc[df_test_index, "mevx_profit"].sum()
    )
    test_slice_df: pd.DataFrame = df_full.loc[df_test_index]
    upper_bound_mevx_market: float = float(
        test_slice_df[test_slice_df["is_MEVx_participation"]]["PROFIT"].sum()
    )

    summary_v1 = EvaluationSummary(
        label="v1 (threshold = WIN_BRIBE)",
        custom_payoff_sum=float(rewards_v1.sum()),
        upper_bound=upper_bound_v1,
        hit_rate=float(hits_v1.mean()),
    )
    summary_v2 = EvaluationSummary(
        label="v2 (threshold = WIN_BRIBE_v2)",
        custom_payoff_sum=float(rewards_v2.sum()),
        upper_bound=upper_bound_v2,
        hit_rate=float(hits_v2.mean()),
    )
    summary_mevx_realized = EvaluationSummary(
        label="MEVx subset (vs realized UB)",
        custom_payoff_sum=float(rewards_mevx_slice.sum()),
        upper_bound=upper_bound_mevx_realized,
        hit_rate=float(hits_mevx_slice.mean()) if mevx_mask.any() else float("nan"),
    )
    summary_mevx_market = EvaluationSummary(
        label="MEVx subset (vs market UB)",
        custom_payoff_sum=float(rewards_mevx_slice.sum()),
        upper_bound=upper_bound_mevx_market,
        hit_rate=float(hits_mevx_slice.mean()) if mevx_mask.any() else float("nan"),
    )

    mevx_hit_rate_pct: float = float(
        (df_full.loc[df_test_index, "mevx_profit"] > 0).mean() * 100.0
    )
    logger.info(
        "Hit rate MEVx (proportion of profitable MEVx): %.5f%%", mevx_hit_rate_pct
    )

    report = StatelessEvaluationReport(
        v1=summary_v1,
        v2=summary_v2,
        mevx_vs_realized=summary_mevx_realized,
        mevx_vs_market=summary_mevx_market,
    )
    for summary in report.summaries():
        log_summary(summary)
    return report
