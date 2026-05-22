"""Plots specific to the joint-autoencoder experiment.

Two figures:

* :func:`plot_two_phase_history_comparison` — cumulative profit on the
  MEVx slice for Phase 1 (history policy trained alongside the AE) vs
  Phase 2 (history policy trained on frozen-AE encoded observations) vs
  the realised MEVx market. This is the "did the embedding help?"
  headline figure.

* :func:`plot_autoencoder_training_losses` — per-PPO-rollout average
  total / reconstruction / KL losses plus the β schedule used during
  joint training. Useful for diagnosing training stability.
"""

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
from embeddings.online_autoencoder import (  # noqa: E402
    OnlineAutoencoderTrainingReport,
)
from envs.history import BribeBanditWithHistoryEnv  # noqa: E402
from evaluation.metrics import action_to_raw_bribe, postprocess_bribe  # noqa: E402
from evaluation.plots import PLOT_STYLE  # noqa: E402


@dataclass(frozen=True)
class TwoPhaseComparisonResult:
    """Cumulative-profit totals on the MEVx slice for the two history phases."""

    pdf_path: Path
    png_path: Path
    n_mevx: int
    sum_mevx: float
    sum_phase_one: float
    sum_phase_two: float

    def as_dict(self) -> dict[str, float | str]:
        return {
            "pdf_path": str(self.pdf_path),
            "png_path": str(self.png_path),
            "n_mevx": float(self.n_mevx),
            "sum_mevx": self.sum_mevx,
            "sum_phase_one": self.sum_phase_one,
            "sum_phase_two": self.sum_phase_two,
        }


logger: logging.Logger = logging.getLogger(__name__)


def plot_two_phase_history_comparison(
    *,
    phase_one_model: PPO,
    phase_two_model: PPO,
    env_test: BribeBanditWithHistoryEnv,
    test_arrays: SplitArrays,
    evaluation: EvaluationSettings,
    output_basename: Path,
) -> TwoPhaseComparisonResult:
    """Cumulative profit on the MEVx slice: Phase 1 vs Phase 2 vs realised MEVx."""

    plt.rcParams.update(PLOT_STYLE)

    mevx_indices: np.ndarray = np.flatnonzero(test_arrays.is_mevx.astype(bool))
    if mevx_indices.size == 0:
        raise ValueError("No MEVx-participation auctions in the test slice.")

    profits_phase_one: np.ndarray = _profits_on_indices_history(
        history_model=phase_one_model,
        env_test=env_test,
        thresholds=test_arrays.win_bribe_mevx,
        mevs=test_arrays.mevs,
        indices=mevx_indices,
        evaluation=evaluation,
    )
    profits_phase_two: np.ndarray = _profits_on_indices_history(
        history_model=phase_two_model,
        env_test=env_test,
        thresholds=test_arrays.win_bribe_mevx,
        mevs=test_arrays.mevs,
        indices=mevx_indices,
        evaluation=evaluation,
    )
    profits_mevx: np.ndarray = np.asarray(test_arrays.mevx_profit, dtype=np.float32)[
        mevx_indices
    ]

    cumulative_phase_one: np.ndarray = np.cumsum(profits_phase_one)
    cumulative_phase_two: np.ndarray = np.cumsum(profits_phase_two)
    cumulative_mevx: np.ndarray = np.cumsum(profits_mevx)

    figure, axes = plt.subplots(figsize=(6.0, 3.2))
    axes.minorticks_on()
    axes.grid(True, which="major", linewidth=0.6, alpha=0.30)
    axes.grid(True, which="minor", linewidth=0.3, alpha=0.20)

    mark_every: int = max(1, mevx_indices.size // 20)
    axes.plot(cumulative_mevx, label="MEVx (realized)", linestyle="--", linewidth=1.2)
    axes.plot(
        cumulative_phase_one,
        label="Phase 1: history + joint AE",
        linestyle="-",
        linewidth=1.4,
        marker="o",
        markersize=2,
        markevery=mark_every,
    )
    axes.plot(
        cumulative_phase_two,
        label="Phase 2: history on frozen-AE latent",
        linestyle=":",
        linewidth=1.4,
        marker="s",
        markersize=2,
        markevery=mark_every,
    )
    axes.set_xlabel("MEVx-participation auctions (chronological)")
    axes.set_ylabel("Cumulative profit")
    axes.set_title("Cumulative Profit on MEVx Slice: Phase 1 vs Phase 2 vs MEVx")
    axes.legend(loc="best", frameon=True)
    figure.tight_layout()

    pdf_path: Path = output_basename.with_suffix(".pdf")
    png_path: Path = output_basename.with_suffix(".png")
    figure.savefig(pdf_path)
    figure.savefig(png_path, dpi=evaluation.plots_dpi)
    plt.close(figure)

    sum_phase_one: float = float(profits_phase_one.sum())
    sum_phase_two: float = float(profits_phase_two.sum())
    sum_mevx: float = float(profits_mevx.sum())

    logger.info("[Totals on MEVx slice | N=%d]", mevx_indices.size)
    logger.info("  MEVx (realized):                       %.2f", sum_mevx)
    logger.info("  Phase 1 (history + joint AE):          %.2f", sum_phase_one)
    logger.info("  Phase 2 (history on frozen-AE latent): %.2f", sum_phase_two)

    return TwoPhaseComparisonResult(
        pdf_path=pdf_path,
        png_path=png_path,
        n_mevx=int(mevx_indices.size),
        sum_mevx=sum_mevx,
        sum_phase_one=sum_phase_one,
        sum_phase_two=sum_phase_two,
    )


def plot_autoencoder_training_losses(
    *,
    training_report: OnlineAutoencoderTrainingReport,
    evaluation: EvaluationSettings,
    output_basename: Path,
) -> tuple[Path, Path]:
    """Plot per-rollout β-VAE losses + β schedule as two stacked panels."""

    plt.rcParams.update(PLOT_STYLE)

    rollout_indices: np.ndarray = np.asarray(
        training_report.rollout_indices, dtype=np.float64
    )
    total_losses: np.ndarray = np.asarray(
        training_report.rollout_total_loss, dtype=np.float64
    )
    reconstruction_losses: np.ndarray = np.asarray(
        training_report.rollout_reconstruction_loss, dtype=np.float64
    )
    kld_losses: np.ndarray = np.asarray(
        training_report.rollout_kld_loss, dtype=np.float64
    )
    betas: np.ndarray = np.asarray(training_report.rollout_betas, dtype=np.float64)

    figure, axes_pair = plt.subplots(nrows=2, ncols=1, figsize=(6.0, 4.0), sharex=True)
    losses_axes, beta_axes = axes_pair
    losses_axes.minorticks_on()
    losses_axes.grid(True, which="major", linewidth=0.6, alpha=0.30)
    losses_axes.grid(True, which="minor", linewidth=0.3, alpha=0.20)
    beta_axes.minorticks_on()
    beta_axes.grid(True, which="major", linewidth=0.6, alpha=0.30)
    beta_axes.grid(True, which="minor", linewidth=0.3, alpha=0.20)

    losses_axes.plot(
        rollout_indices, total_losses, label="Total (per-sample)", linewidth=1.2
    )
    losses_axes.plot(
        rollout_indices,
        reconstruction_losses,
        label="Reconstruction",
        linewidth=1.0,
        linestyle="--",
    )
    losses_axes.plot(
        rollout_indices,
        kld_losses,
        label="KL divergence",
        linewidth=1.0,
        linestyle=":",
    )
    losses_axes.set_ylabel("Loss (per sample)")
    losses_axes.set_title("Joint Autoencoder Training Losses per PPO Rollout")
    losses_axes.legend(loc="best", frameon=True)

    beta_axes.plot(rollout_indices, betas, color="tab:purple", linewidth=1.2)
    beta_axes.set_xlabel("PPO rollout index")
    beta_axes.set_ylabel("β")
    beta_axes.set_title("β schedule (KL annealing)")

    figure.tight_layout()

    pdf_path: Path = output_basename.with_suffix(".pdf")
    png_path: Path = output_basename.with_suffix(".png")
    figure.savefig(pdf_path)
    figure.savefig(png_path, dpi=evaluation.plots_dpi)
    plt.close(figure)

    return pdf_path, png_path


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
