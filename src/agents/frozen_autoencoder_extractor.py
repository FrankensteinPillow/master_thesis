"""Features extractor that passes history observations through a trained LSTM-VAE.

Phase 2 of the joint-autoencoder experiment reuses the same
``BribeBanditWithHistoryEnv`` and the same underlying base-RL feature
layout as Phase 1, but instead of letting the PPO policy see the flat
``K * (D + 1)``-dim observation directly the observation is first
encoded through the LSTM-VAE trained during Phase 1. The policy network
therefore operates on the autoencoder's ``latent_dim``-dimensional
posterior mean ``mu`` — a compressed, temporally-aware representation of
the observation window.

The extractor is instantiated by stable-baselines3 at policy
construction time via ``policy_kwargs``; the caller passes the
pre-trained autoencoder instance through ``features_extractor_kwargs``
so we do not need to reload weights inside the extractor itself. A
``freeze_encoder`` flag gates whether the encoder participates in
backpropagation during Phase 2 PPO training — the default
``freeze_encoder=True`` mirrors the experimental hypothesis that the
encoder should act as a fixed feature transform.
"""

from __future__ import annotations

import gymnasium as gym
import torch
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from embeddings.online_autoencoder import reshape_history_observation_tensor
from embeddings.vae_model import LSTMVariationalAutoencoder


class AutoencoderEncoderFeaturesExtractor(BaseFeaturesExtractor):
    """Encode the flat history observation through a pre-trained LSTM-VAE encoder.

    The output of ``forward`` is the posterior mean ``mu`` — using ``mu``
    rather than a reparameterised sample keeps the policy input
    deterministic given the observation, which is important for PPO's
    advantage estimates to stay consistent across rollouts.
    """

    def __init__(
        self,
        observation_space: gym.spaces.Box,
        autoencoder: LSTMVariationalAutoencoder,
        history_size: int,
        feature_dimension_per_step: int,
        freeze_encoder: bool,
    ) -> None:
        super().__init__(
            observation_space=observation_space,
            features_dim=autoencoder.latent_dimension,
        )
        self.autoencoder: LSTMVariationalAutoencoder = autoencoder
        self.history_size: int = int(history_size)
        self.feature_dimension_per_step: int = int(feature_dimension_per_step)
        self.freeze_encoder: bool = bool(freeze_encoder)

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

        if self.freeze_encoder:
            for parameter in self.autoencoder.parameters():
                parameter.requires_grad = False

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        reshaped_observations: torch.Tensor = reshape_history_observation_tensor(
            observations,
            history_size=self.history_size,
            feature_dimension_per_step=self.feature_dimension_per_step,
        )
        if self.freeze_encoder:
            with torch.no_grad():
                mu, _ = self.autoencoder.encode(reshaped_observations)
            return mu.detach()
        mu, _ = self.autoencoder.encode(reshaped_observations)
        return mu
