"""Cumulative-profit plot comparing MEVx (realized) vs stateless vs history policy."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless by default — CLI runs must not pop windows

import matplotlib.pyplot as plt  # noqa: E402 (must come after use())
import numpy as np  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402

from config import EvaluationSettings  # noqa: E402
from data.splits import SplitArrays  # noqa: E402
from envs.history import BribeBanditWithHistoryEnv  # noqa: E402
from evaluation.metrics import action_to_raw_bribe, postprocess_bribe  # noqa: E402

PLOT_STYLE: dict[str, float | str] = {
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linewidth": 0.6,
    "savefig.bbox": "tight",
}


@dataclass(frozen=True)
class MevxComparisonResult:
    pdf_path: Path
    png_path: Path
    n_mevx: int
    sum_mevx: float
    sum_stateless: float
    sum_history: float

    def as_dict(self) -> dict[str, float | str]:
        return {
            "pdf_path": str(self.pdf_path),
            "png_path": str(self.png_path),
            "n_mevx": float(self.n_mevx),
            "sum_mevx": self.sum_mevx,
            "sum_stateless": self.sum_stateless,
            "sum_history": self.sum_history,
        }


logger: logging.Logger = logging.getLogger(__name__)


def plot_mevx_comparison(
    *,
    stateless_model: PPO,
    history_model: PPO,
    env_test: BribeBanditWithHistoryEnv,
    test_arrays: SplitArrays,
    evaluation: EvaluationSettings,
    output_basename: Path,
) -> MevxComparisonResult:
    """Produce a cumulative profit plot over the MEVx-participation test slice."""

    plt.rcParams.update(PLOT_STYLE)

    mevx_indices: np.ndarray = np.flatnonzero(test_arrays.is_mevx.astype(bool))
    if mevx_indices.size == 0:
        raise ValueError("No MEVx-participation auctions in the test slice.")

    profits_stateless: np.ndarray = _profits_on_indices_stateless(
        stateless_model=stateless_model,
        states=test_arrays.states,
        thresholds=test_arrays.win_bribe_mevx,
        mevs=test_arrays.mevs,
        indices=mevx_indices,
        evaluation=evaluation,
    )
    profits_history: np.ndarray = _profits_on_indices_history(
        history_model=history_model,
        env_test=env_test,
        thresholds=test_arrays.win_bribe_mevx,
        mevs=test_arrays.mevs,
        indices=mevx_indices,
        evaluation=evaluation,
    )
    profits_mevx: np.ndarray = np.asarray(test_arrays.mevx_profit, dtype=np.float32)[
        mevx_indices
    ]

    cumulative_stateless: np.ndarray = np.cumsum(profits_stateless)
    cumulative_history: np.ndarray = np.cumsum(profits_history)
    cumulative_mevx: np.ndarray = np.cumsum(profits_mevx)

    figure, axes = plt.subplots(figsize=(6.0, 3.2))
    axes.minorticks_on()
    axes.grid(True, which="major", linewidth=0.6, alpha=0.30)
    axes.grid(True, which="minor", linewidth=0.3, alpha=0.20)

    mark_every: int = max(1, mevx_indices.size // 20)
    axes.plot(cumulative_mevx, label="MEVx (realized)", linestyle="--", linewidth=1.2)
    axes.plot(
        cumulative_stateless,
        label="Stateless policy",
        linestyle="-",
        linewidth=1.4,
        marker="o",
        markersize=2,
        markevery=mark_every,
    )
    axes.plot(
        cumulative_history,
        label="History-conditioned policy",
        linestyle=":",
        linewidth=1.4,
        marker="s",
        markersize=2,
        markevery=mark_every,
    )
    axes.set_xlabel("MEVx-participation auctions (chronological)")
    axes.set_ylabel("Cumulative profit")
    axes.set_title("Cumulative Profit on MEVx Slice: Realized MEVx vs. Policies")
    axes.legend(loc="best", frameon=True)
    figure.tight_layout()

    pdf_path: Path = output_basename.with_suffix(".pdf")
    png_path: Path = output_basename.with_suffix(".png")
    figure.savefig(pdf_path)
    figure.savefig(png_path, dpi=evaluation.plots_dpi)
    plt.close(figure)

    sum_stateless: float = float(profits_stateless.sum())
    sum_history: float = float(profits_history.sum())
    sum_mevx: float = float(profits_mevx.sum())

    logger.info("[Totals on MEVx slice | N=%d]", mevx_indices.size)
    logger.info("  MEVx (realized):            %.2f", sum_mevx)
    logger.info("  Stateless policy:           %.2f", sum_stateless)
    logger.info("  History-conditioned policy: %.2f", sum_history)

    return MevxComparisonResult(
        pdf_path=pdf_path,
        png_path=png_path,
        n_mevx=int(mevx_indices.size),
        sum_mevx=sum_mevx,
        sum_stateless=sum_stateless,
        sum_history=sum_history,
    )


def _profits_on_indices_stateless(
    *,
    stateless_model: PPO,
    states: np.ndarray,
    thresholds: np.ndarray,
    mevs: np.ndarray,
    indices: np.ndarray,
    evaluation: EvaluationSettings,
) -> np.ndarray:
    out: np.ndarray = np.zeros(len(indices), dtype=np.float32)
    for output_position, example_index in enumerate(indices):
        observation: np.ndarray = states[example_index]
        action, _ = stateless_model.predict(observation, deterministic=True)
        bribe: float = postprocess_bribe(
            raw_bribe=action_to_raw_bribe(action),
            post_shift=evaluation.post_shift,
            post_cap=evaluation.post_cap,
        )
        out[output_position] = (
            float(mevs[example_index]) * (1.0 - bribe)
            if bribe > thresholds[example_index]
            else 0.0
        )
    return out


def _profits_on_indices_history(
    *,
    history_model: PPO,
    env_test: BribeBanditWithHistoryEnv,
    thresholds: np.ndarray,
    mevs: np.ndarray,
    indices: np.ndarray,
    evaluation: EvaluationSettings,
) -> np.ndarray:
    out: np.ndarray = np.zeros(len(indices), dtype=np.float32)
    env_test.random_generator = np.random.default_rng(evaluation.mc_hist_seed_base)
    for output_position, example_index in enumerate(indices):
        observation: np.ndarray = env_test.build_observation(int(example_index))
        action, _ = history_model.predict(observation, deterministic=True)
        bribe: float = postprocess_bribe(
            raw_bribe=action_to_raw_bribe(action),
            post_shift=evaluation.post_shift,
            post_cap=evaluation.post_cap,
        )
        out[output_position] = (
            float(mevs[example_index]) * (1.0 - bribe)
            if bribe > thresholds[example_index]
            else 0.0
        )
    return out
