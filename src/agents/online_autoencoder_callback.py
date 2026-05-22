"""SB3 callback that trains the LSTM-VAE jointly with the Phase 1 PPO policy.

The callback retains history-env observations collected during PPO
rollouts in a fixed-size numpy replay buffer. After each rollout the
callback samples ``updates_per_rollout`` mini-batches from the buffer
and performs β-VAE gradient updates on them. Per-rollout averaged losses
and the β schedule are accumulated in an
:class:`OnlineAutoencoderTrainingReport` so the experiment can persist a
diagnostic plot afterwards.
"""

from __future__ import annotations

import logging

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback

from config import JointAutoencoderSettings
from embeddings.online_autoencoder import (
    AutoencoderStepMetrics,
    OnlineAutoencoderTrainingReport,
    beta_for_rollout,
    reshape_history_observation_batch,
    train_autoencoder_batch,
)
from embeddings.vae_model import LSTMVariationalAutoencoder

logger: logging.Logger = logging.getLogger(__name__)


class OnlineAutoencoderTrainingCallback(BaseCallback):
    """Train ``autoencoder`` on observations visited by the wrapped PPO agent."""

    def __init__(
        self,
        *,
        autoencoder: LSTMVariationalAutoencoder,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        history_size: int,
        feature_dimension_per_step: int,
        settings: JointAutoencoderSettings,
    ) -> None:
        super().__init__()
        self.autoencoder: LSTMVariationalAutoencoder = autoencoder
        self.optimizer: torch.optim.Optimizer = optimizer
        self.device: torch.device = device
        self.history_size: int = int(history_size)
        self.feature_dimension_per_step: int = int(feature_dimension_per_step)
        self.settings: JointAutoencoderSettings = settings

        observation_dimension: int = self.history_size * (
            self.feature_dimension_per_step + 1
        )
        self._replay_buffer: np.ndarray = np.zeros(
            (settings.replay_buffer_size, observation_dimension), dtype=np.float32
        )
        self._replay_next_slot: int = 0
        self._replay_filled: int = 0

        self._rollout_counter: int = 0
        self._rollout_indices: list[int] = []
        self._rollout_total_losses: list[float] = []
        self._rollout_reconstruction_losses: list[float] = []
        self._rollout_kld_losses: list[float] = []
        self._rollout_betas: list[float] = []

    @property
    def training_report(self) -> OnlineAutoencoderTrainingReport:
        """Snapshot of per-rollout losses accumulated so far."""

        return OnlineAutoencoderTrainingReport(
            rollout_indices=list(self._rollout_indices),
            rollout_total_loss=list(self._rollout_total_losses),
            rollout_reconstruction_loss=list(self._rollout_reconstruction_losses),
            rollout_kld_loss=list(self._rollout_kld_losses),
            rollout_betas=list(self._rollout_betas),
        )

    def _on_step(self) -> bool:
        return True

    def _on_rollout_end(self) -> None:
        freshly_collected_observations: np.ndarray = (
            self._extract_rollout_observations()
        )
        self._append_to_replay_buffer(freshly_collected_observations)

        if self._replay_filled < self.settings.minibatch_size:
            return

        beta_value: float = beta_for_rollout(
            rollout_index=self._rollout_counter,
            warmup_rollouts=self.settings.beta_warmup_rollouts,
            beta_max=self.settings.beta_max,
        )

        accumulated_total: float = 0.0
        accumulated_reconstruction: float = 0.0
        accumulated_kld: float = 0.0
        for _ in range(self.settings.updates_per_rollout):
            sampled_indices: np.ndarray = np.random.choice(
                self._replay_filled,
                size=self.settings.minibatch_size,
                replace=False,
            )
            sampled_observations: np.ndarray = self._replay_buffer[sampled_indices]
            sampled_reshaped: np.ndarray = reshape_history_observation_batch(
                sampled_observations,
                history_size=self.history_size,
                feature_dimension_per_step=self.feature_dimension_per_step,
            )
            batch_tensor: torch.Tensor = torch.tensor(
                sampled_reshaped, dtype=torch.float32, device=self.device
            )
            step_metrics: AutoencoderStepMetrics = train_autoencoder_batch(
                model=self.autoencoder,
                optimizer=self.optimizer,
                batch_tensor=batch_tensor,
                beta=beta_value,
            )
            accumulated_total += step_metrics.total
            accumulated_reconstruction += step_metrics.reconstruction
            accumulated_kld += step_metrics.kld

        average_total: float = accumulated_total / self.settings.updates_per_rollout
        average_reconstruction: float = (
            accumulated_reconstruction / self.settings.updates_per_rollout
        )
        average_kld: float = accumulated_kld / self.settings.updates_per_rollout

        self._rollout_indices.append(self._rollout_counter)
        self._rollout_total_losses.append(average_total)
        self._rollout_reconstruction_losses.append(average_reconstruction)
        self._rollout_kld_losses.append(average_kld)
        self._rollout_betas.append(beta_value)

        should_log_progress: bool = (self._rollout_counter + 1) % max(
            1, self.settings.log_every_n_rollouts
        ) == 0
        if should_log_progress:
            logger.info(
                "AE rollout %d | β=%.3f | total=%.4f | recon=%.4f | kld=%.4f | buffer=%d",
                self._rollout_counter + 1,
                beta_value,
                average_total,
                average_reconstruction,
                average_kld,
                self._replay_filled,
            )

        self._rollout_counter += 1

    def _extract_rollout_observations(self) -> np.ndarray:
        rollout_observations: np.ndarray = np.asarray(
            self.model.rollout_buffer.observations, dtype=np.float32
        )
        return rollout_observations.reshape(-1, rollout_observations.shape[-1])

    def _append_to_replay_buffer(self, new_observations: np.ndarray) -> None:
        buffer_capacity: int = self._replay_buffer.shape[0]
        for start in range(0, new_observations.shape[0], buffer_capacity):
            chunk: np.ndarray = new_observations[start : start + buffer_capacity]
            chunk_size: int = chunk.shape[0]
            end_slot: int = self._replay_next_slot + chunk_size
            if end_slot <= buffer_capacity:
                self._replay_buffer[self._replay_next_slot : end_slot] = chunk
            else:
                first_part: int = buffer_capacity - self._replay_next_slot
                self._replay_buffer[self._replay_next_slot :] = chunk[:first_part]
                self._replay_buffer[: chunk_size - first_part] = chunk[first_part:]
            self._replay_next_slot = (
                self._replay_next_slot + chunk_size
            ) % buffer_capacity
            self._replay_filled = min(buffer_capacity, self._replay_filled + chunk_size)
