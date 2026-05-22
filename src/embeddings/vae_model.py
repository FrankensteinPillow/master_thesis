"""LSTM-based variational autoencoder for sequence representation.

Encoder: reads a (batch, seq_len, input_dim) tensor through a single-layer
LSTM and produces ``mu`` / ``logvar`` for the latent posterior.

Decoder: takes a sampled latent vector, repeats it across ``seq_len``
timesteps, and reconstructs the input through a second LSTM + linear head.

The training objective is the standard ELBO: per-element MSE reconstruction
plus KL divergence to a unit Gaussian prior.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as nn_functional

VAEForwardResult = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


@dataclass(frozen=True)
class VAELossBreakdown:
    """Components of the VAE loss for diagnostics and logging."""

    total: torch.Tensor
    reconstruction: torch.Tensor
    kld: torch.Tensor


class LSTMVariationalAutoencoder(nn.Module):
    """LSTM encoder → reparameterised latent → LSTM decoder."""

    def __init__(
        self,
        *,
        input_dimension: int,
        hidden_dimension: int,
        latent_dimension: int,
    ) -> None:
        super().__init__()
        self.encoder_lstm: nn.LSTM = nn.LSTM(
            input_size=input_dimension,
            hidden_size=hidden_dimension,
            batch_first=True,
        )
        self.fc_mu: nn.Linear = nn.Linear(hidden_dimension, latent_dimension)
        self.fc_logvar: nn.Linear = nn.Linear(hidden_dimension, latent_dimension)

        self.decoder_lstm: nn.LSTM = nn.LSTM(
            input_size=latent_dimension,
            hidden_size=hidden_dimension,
            batch_first=True,
        )
        self.fc_out: nn.Linear = nn.Linear(hidden_dimension, input_dimension)

        self.input_dimension: int = input_dimension
        self.hidden_dimension: int = hidden_dimension
        self.latent_dimension: int = latent_dimension

    def encode(self, x_input: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        _, (final_hidden_state, _) = self.encoder_lstm(x_input)
        hidden_squeezed: torch.Tensor = final_hidden_state.squeeze(0)
        return self.fc_mu(hidden_squeezed), self.fc_logvar(hidden_squeezed)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        standard_deviation: torch.Tensor = torch.exp(0.5 * logvar)
        gaussian_noise: torch.Tensor = torch.randn_like(standard_deviation)
        return mu + gaussian_noise * standard_deviation

    def decode(self, latent: torch.Tensor, sequence_length: int) -> torch.Tensor:
        latent_repeated: torch.Tensor = latent.unsqueeze(1).repeat(
            1, sequence_length, 1
        )
        decoded_sequence, _ = self.decoder_lstm(latent_repeated)
        return self.fc_out(decoded_sequence)

    def forward(self, x_input: torch.Tensor) -> VAEForwardResult:
        sequence_length: int = x_input.size(1)
        mu, logvar = self.encode(x_input)
        latent: torch.Tensor = self.reparameterize(mu, logvar)
        reconstruction: torch.Tensor = self.decode(latent, sequence_length)
        return reconstruction, mu, logvar


def compute_vae_loss(
    *,
    reconstruction: torch.Tensor,
    target: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    beta: float = 1.0,
) -> VAELossBreakdown:
    """β-ELBO objective: sum-of-squared-errors reconstruction + ``β * KL(N(0, I))``.

    With ``beta < 1`` (KL annealing during warmup) the model is encouraged to
    use the latent capacity for reconstruction first, before KL regularisation
    pulls the posterior back toward the prior. This avoids the well-known
    posterior-collapse failure mode where the encoder learns to ignore the
    input.
    """

    reconstruction_loss: torch.Tensor = nn_functional.mse_loss(
        reconstruction, target, reduction="sum"
    )
    kl_divergence: torch.Tensor = -0.5 * torch.sum(
        1.0 + logvar - mu.pow(2) - logvar.exp()
    )
    total_loss: torch.Tensor = reconstruction_loss + float(beta) * kl_divergence
    return VAELossBreakdown(
        total=total_loss,
        reconstruction=reconstruction_loss,
        kld=kl_divergence,
    )
