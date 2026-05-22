"""Online LSTM-VAE trained on history-env observations during RL rollouts.

The ``BribeBanditWithHistoryEnv`` emits a flat observation of the form
``[f_1, ..., f_K, wb_1, ..., wb_K]`` where ``f_t`` is a ``D``-dim feature
vector for the ``t``-th retained tic and ``wb_t`` is that tic's
``win_bribe``. This module reshapes such observations into a
``(batch, K, D + 1)`` tensor suitable for the existing
:class:`LSTMVariationalAutoencoder`, and provides a single training step
plus a dataclass for per-rollout training diagnostics.

The caller (the joint-autoencoder SB3 callback) owns the replay buffer
and the rollout loop; this module only handles the per-step math and the
reshape contract, which keeps the callback focused on lifecycle hooks.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import torch

from embeddings.vae_model import LSTMVariationalAutoencoder, compute_vae_loss

logger: logging.Logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AutoencoderStepMetrics:
    """Average losses accumulated over a single ``train_autoencoder_batch`` call."""

    total: float
    reconstruction: float
    kld: float


@dataclass(frozen=True)
class OnlineAutoencoderTrainingReport:
    """Per-rollout averaged losses + the β schedule used during training.

    Each list entry corresponds to one PPO rollout (callback ``on_rollout_end``
    firing); the values are averages across the ``updates_per_rollout``
    mini-batch updates performed that rollout.
    """

    rollout_total_loss: list[float]
    rollout_reconstruction_loss: list[float]
    rollout_kld_loss: list[float]
    rollout_betas: list[float]
    rollout_indices: list[int]

    def as_dict(self) -> dict[str, list[float] | list[int]]:
        return {
            "rollout_indices": self.rollout_indices,
            "rollout_total_loss": self.rollout_total_loss,
            "rollout_reconstruction_loss": self.rollout_reconstruction_loss,
            "rollout_kld_loss": self.rollout_kld_loss,
            "rollout_betas": self.rollout_betas,
        }


def resolve_torch_device(device_string: str) -> torch.device:
    """Mirror :func:`embeddings.trainer._resolve_torch_device` in one place."""

    if device_string == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_string)


def reshape_history_observation_batch(
    observations: np.ndarray,
    *,
    history_size: int,
    feature_dimension_per_step: int,
) -> np.ndarray:
    """Reshape flat history-env observations into ``(batch, K, D + 1)``.

    The env lays the observation out as
    ``concat(feature_slab.reshape(K * D), win_bribe_slab)``; this function
    reverses that layout by slicing off the ``K * D`` feature block and
    the trailing ``K`` win-bribe scalars, then stacking them along the
    last axis so each of the ``K`` tics becomes a ``D + 1``-dim vector.
    """

    if observations.ndim != 2:
        raise ValueError(
            "Expected observations of shape (batch, obs_dim); "
            f"got shape {observations.shape!r}."
        )
    feature_slab_size: int = history_size * feature_dimension_per_step
    expected_observation_size: int = feature_slab_size + history_size
    actual_observation_size: int = int(observations.shape[1])
    if expected_observation_size != actual_observation_size:
        raise ValueError(
            "Observation size mismatch: "
            f"history_size={history_size} * (feature_dim={feature_dimension_per_step} + 1) "
            f"= {expected_observation_size}, but flat observation has "
            f"{actual_observation_size} entries."
        )

    batch_size: int = int(observations.shape[0])
    feature_slab: np.ndarray = observations[:, :feature_slab_size].reshape(
        batch_size, history_size, feature_dimension_per_step
    )
    win_bribe_slab: np.ndarray = observations[:, feature_slab_size:].reshape(
        batch_size, history_size, 1
    )
    return np.concatenate([feature_slab, win_bribe_slab], axis=2)


def reshape_history_observation_tensor(
    observations: torch.Tensor,
    *,
    history_size: int,
    feature_dimension_per_step: int,
) -> torch.Tensor:
    """Same contract as :func:`reshape_history_observation_batch` on tensors."""

    batch_size: int = observations.shape[0]
    feature_slab_size: int = history_size * feature_dimension_per_step
    feature_slab: torch.Tensor = observations[:, :feature_slab_size].view(
        batch_size, history_size, feature_dimension_per_step
    )
    win_bribe_slab: torch.Tensor = observations[:, feature_slab_size:].view(
        batch_size, history_size, 1
    )
    return torch.cat([feature_slab, win_bribe_slab], dim=2)


def train_autoencoder_batch(
    *,
    model: LSTMVariationalAutoencoder,
    optimizer: torch.optim.Optimizer,
    batch_tensor: torch.Tensor,
    beta: float,
) -> AutoencoderStepMetrics:
    """Perform one optimiser step on the β-VAE objective."""

    model.train()
    optimizer.zero_grad()
    reconstruction, mu, logvar = model(batch_tensor)
    loss_breakdown = compute_vae_loss(
        reconstruction=reconstruction,
        target=batch_tensor,
        mu=mu,
        logvar=logvar,
        beta=beta,
    )
    loss_breakdown.total.backward()
    optimizer.step()

    batch_size: int = int(batch_tensor.shape[0])
    return AutoencoderStepMetrics(
        total=float(loss_breakdown.total.item()) / batch_size,
        reconstruction=float(loss_breakdown.reconstruction.item()) / batch_size,
        kld=float(loss_breakdown.kld.item()) / batch_size,
    )


def beta_for_rollout(
    *,
    rollout_index: int,
    warmup_rollouts: int,
    beta_max: float,
) -> float:
    """Linear KL-annealing schedule indexed by PPO rollout count."""

    if warmup_rollouts <= 0:
        return float(beta_max)
    progress: float = min(1.0, float(rollout_index + 1) / float(warmup_rollouts))
    return float(beta_max) * progress
