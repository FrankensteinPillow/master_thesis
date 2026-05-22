"""Custom features extractor for the history-conditioned bandit observation.

The history env emits a flat observation built as
``concat(features_slab.reshape(K * D), win_bribe_slab)`` where ``K`` is
the number of historical tics in the observation and ``D`` is the
feature dimension per tic. With route embeddings as the base feature
``D`` becomes the embedding dimension and the flat layout discards the
sequential structure of the observation.

This extractor reshapes the obs back into ``(batch, K, D + 1)`` (per-step
features concatenated with that step's win-bribe) and runs a single-layer
LSTM over the K steps. The final hidden state is returned as the policy's
feature vector — the policy network then operates on a temporally
aggregated representation rather than the raw flattened slab.
"""

from __future__ import annotations

import gymnasium as gym
import torch
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class HistoryLSTMFeaturesExtractor(BaseFeaturesExtractor):
    """LSTM-over-K-tics feature extractor for ``BribeBanditWithHistoryEnv``."""

    def __init__(
        self,
        observation_space: gym.spaces.Box,
        history_size: int,
        feature_dimension_per_step: int,
        lstm_hidden_size: int,
    ) -> None:
        super().__init__(
            observation_space=observation_space, features_dim=lstm_hidden_size
        )
        self.history_size: int = int(history_size)
        self.feature_dimension_per_step: int = int(feature_dimension_per_step)
        self.lstm: nn.LSTM = nn.LSTM(
            input_size=feature_dimension_per_step + 1,
            hidden_size=lstm_hidden_size,
            batch_first=True,
        )

        expected_observation_size: int = self.history_size * (
            self.feature_dimension_per_step + 1
        )
        actual_observation_size: int = int(observation_space.shape[0])
        if expected_observation_size != actual_observation_size:
            raise ValueError(
                "Observation size mismatch: "
                f"history_size={history_size} * (feature_dim={feature_dimension_per_step} + 1) "
                f"= {expected_observation_size}, but observation_space has "
                f"{actual_observation_size} entries."
            )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        batch_size: int = observations.shape[0]
        feature_slab_size: int = self.history_size * self.feature_dimension_per_step
        feature_slab: torch.Tensor = observations[:, :feature_slab_size].view(
            batch_size, self.history_size, self.feature_dimension_per_step
        )
        win_bribe_slab: torch.Tensor = observations[:, feature_slab_size:].view(
            batch_size, self.history_size, 1
        )
        per_step_input: torch.Tensor = torch.cat([feature_slab, win_bribe_slab], dim=2)
        _, (final_hidden_state, _) = self.lstm(per_step_input)
        return final_hidden_state.squeeze(0)
