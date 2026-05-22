"""Learnable ``W·embedding`` projection layers used by ``random_embeddings_rl``.

The control experiment wants to answer the question "does the embedding
content matter at all, or is the PPO policy just exploiting the shape of
the observation?". To answer it fairly, each random embedding is passed
through a trainable linear layer ``W`` *before* reaching the shared MLP
policy/value networks of PPO. That layer is what ``embedding_rl`` never
has — its VAE-embeddings go straight into the MLP — so we add it here as
part of the policy itself, letting the agent linearly re-weight the
random coordinates during training.

Two concrete extractors implement that injection:

* :class:`StatelessProjectionFeaturesExtractor` — the stateless
  environment's observation is a single ``(D,)`` embedding, so ``W`` is
  applied to the whole vector.
* :class:`HistoryProjectionFeaturesExtractor` — the history environment
  emits ``(K*D + K,)`` (the flattened K-tic feature slab followed by the
  K win-bribes). The projection layer acts only on the embedding slab
  (per-step), leaving the ``win_bribe`` dimension untouched, then the
  slab is flattened back into the shape the downstream MLP expects.
"""

from __future__ import annotations

import gymnasium as gym
import torch
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class StatelessProjectionFeaturesExtractor(BaseFeaturesExtractor):
    """Learnable ``W·embedding`` projection for the stateless observation."""

    def __init__(
        self,
        observation_space: gym.spaces.Box,
        projected_dim: int,
    ) -> None:
        super().__init__(
            observation_space=observation_space, features_dim=int(projected_dim)
        )
        input_dim: int = int(observation_space.shape[0])
        self.input_dim: int = input_dim
        self.projected_dim: int = int(projected_dim)
        self.projection: nn.Linear = nn.Linear(input_dim, self.projected_dim)

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.projection(observations)


class HistoryProjectionFeaturesExtractor(BaseFeaturesExtractor):
    """Learnable ``W·embedding`` projection per history tic.

    The env observation is laid out as
    ``concat(feature_slab.reshape(K * D), win_bribe_slab)`` (see
    :mod:`envs.history`). Reshape back to ``(K, D)``, project each tic
    with the shared linear layer ``W``, concatenate the untouched
    per-tic ``win_bribe`` column, and flatten again before handing the
    tensor to the downstream MLP.
    """

    def __init__(
        self,
        observation_space: gym.spaces.Box,
        history_size: int,
        feature_dimension_per_step: int,
        projected_dim: int,
    ) -> None:
        self.history_size: int = int(history_size)
        self.feature_dimension_per_step: int = int(feature_dimension_per_step)
        self.projected_dim: int = int(projected_dim)

        expected_observation_size: int = self.history_size * (
            self.feature_dimension_per_step + 1
        )
        actual_observation_size: int = int(observation_space.shape[0])
        if expected_observation_size != actual_observation_size:
            raise ValueError(
                "Observation size mismatch: "
                f"history_size={history_size} * "
                f"(feature_dim={feature_dimension_per_step} + 1) "
                f"= {expected_observation_size}, but observation_space has "
                f"{actual_observation_size} entries."
            )

        output_dim: int = self.history_size * (self.projected_dim + 1)
        super().__init__(observation_space=observation_space, features_dim=output_dim)
        self.projection: nn.Linear = nn.Linear(
            self.feature_dimension_per_step, self.projected_dim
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
        projected_features: torch.Tensor = self.projection(feature_slab)
        combined: torch.Tensor = torch.cat([projected_features, win_bribe_slab], dim=2)
        return combined.reshape(
            batch_size, self.history_size * (self.projected_dim + 1)
        )
