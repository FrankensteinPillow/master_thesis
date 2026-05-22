"""Train an LSTM-VAE on padded route sequences and extract per-route embeddings."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from config import EmbeddingSettings
from embeddings.time_series import PaddedRouteSequences
from embeddings.vae_model import (
    LSTMVariationalAutoencoder,
    VAELossBreakdown,
    compute_vae_loss,
)

LOG_EVERY_N_EPOCHS: int = 10


@dataclass(frozen=True)
class VAETrainingReport:
    """Per-epoch losses + the final test loss + the per-epoch β schedule."""

    epoch_train_losses: list[float]
    epoch_betas: list[float]
    final_test_loss: float


@dataclass(frozen=True)
class RouteEmbeddingResult:
    """Output of :func:`train_route_embedder` — one embedding per encoded route."""

    routes: list[str]
    embeddings: np.ndarray
    model: LSTMVariationalAutoencoder
    training_report: VAETrainingReport


logger: logging.Logger = logging.getLogger(__name__)


def _resolve_torch_device(device_string: str) -> torch.device:
    if device_string == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_string)


def _beta_for_epoch(*, epoch_index: int, warmup_epochs: int, beta_max: float) -> float:
    """Linear KL warmup: β grows from 0 to ``beta_max`` over ``warmup_epochs``."""

    if warmup_epochs <= 0:
        return float(beta_max)
    progress: float = min(1.0, float(epoch_index + 1) / float(warmup_epochs))
    return float(beta_max) * progress


def train_route_embedder(
    train_sequences_pack: PaddedRouteSequences,
    inference_sequences_pack: PaddedRouteSequences,
    settings: EmbeddingSettings,
) -> RouteEmbeddingResult:
    """Fit an LSTM-VAE on the train pack and embed every route in the inference pack.

    The two packs let us avoid leakage: the VAE only sees ``train_sequences_pack``
    (built from train-period rows only) but is then evaluated on every route
    in ``inference_sequences_pack`` so that downstream RL has an embedding for
    every row in the dataframe — including routes whose only history happens
    to fall in the test period.

    Within ``train_sequences_pack`` an additional route-level train/val split
    is performed so the reported ``final_test_loss`` is honest (a held-out
    set of routes the encoder never trained on).
    """

    if (
        train_sequences_pack.feature_dimension
        != inference_sequences_pack.feature_dimension
    ):
        raise ValueError("Train and inference packs must share the feature dimension.")

    device: torch.device = _resolve_torch_device(settings.device)
    logger.info(
        "Training LSTM-VAE on %d train routes (max_seq_len=%d, n_features=%d) on %s",
        len(train_sequences_pack.routes),
        train_sequences_pack.sequences.shape[1],
        train_sequences_pack.feature_dimension,
        device,
    )

    train_split_sequences, val_split_sequences, _, _ = train_test_split(
        train_sequences_pack.sequences,
        train_sequences_pack.routes,
        test_size=settings.train_route_test_size,
        random_state=settings.train_route_random_state,
    )

    train_loader: DataLoader = DataLoader(
        TensorDataset(torch.tensor(train_split_sequences, dtype=torch.float32)),
        batch_size=settings.batch_size,
        shuffle=True,
    )
    val_loader: DataLoader = DataLoader(
        TensorDataset(torch.tensor(val_split_sequences, dtype=torch.float32)),
        batch_size=settings.batch_size,
        shuffle=False,
    )

    model: LSTMVariationalAutoencoder = LSTMVariationalAutoencoder(
        input_dimension=train_sequences_pack.feature_dimension,
        hidden_dimension=settings.hidden_dim,
        latent_dimension=settings.latent_dim,
    ).to(device)
    optimizer: torch.optim.Optimizer = torch.optim.Adam(
        model.parameters(), lr=settings.learning_rate
    )

    epoch_train_losses: list[float] = []
    epoch_betas: list[float] = []
    for epoch_index in range(settings.epochs):
        beta_value: float = _beta_for_epoch(
            epoch_index=epoch_index,
            warmup_epochs=settings.beta_warmup_epochs,
            beta_max=settings.beta_max,
        )
        epoch_betas.append(beta_value)

        model.train()
        accumulated_loss: float = 0.0
        for (batch_tensor,) in train_loader:
            batch_tensor = batch_tensor.to(device)
            optimizer.zero_grad()
            reconstruction, mu, logvar = model(batch_tensor)
            loss_breakdown: VAELossBreakdown = compute_vae_loss(
                reconstruction=reconstruction,
                target=batch_tensor,
                mu=mu,
                logvar=logvar,
                beta=beta_value,
            )
            loss_breakdown.total.backward()
            optimizer.step()
            accumulated_loss += float(loss_breakdown.total.item())

        average_train_loss: float = accumulated_loss / len(train_loader.dataset)
        epoch_train_losses.append(average_train_loss)

        if (epoch_index + 1) % LOG_EVERY_N_EPOCHS == 0:
            logger.info(
                "Epoch [%d/%d] | β=%.3f | Train Loss: %.4f",
                epoch_index + 1,
                settings.epochs,
                beta_value,
                average_train_loss,
            )

    model.eval()
    accumulated_val_loss: float = 0.0
    with torch.no_grad():
        for (batch_tensor,) in val_loader:
            batch_tensor = batch_tensor.to(device)
            reconstruction, mu, logvar = model(batch_tensor)
            loss_breakdown = compute_vae_loss(
                reconstruction=reconstruction,
                target=batch_tensor,
                mu=mu,
                logvar=logvar,
                beta=settings.beta_max,
            )
            accumulated_val_loss += float(loss_breakdown.total.item())
    final_val_loss: float = accumulated_val_loss / len(val_loader.dataset)
    logger.info("Final VAE validation loss: %.4f", final_val_loss)

    with torch.no_grad():
        all_sequences_tensor: torch.Tensor = torch.tensor(
            inference_sequences_pack.sequences, dtype=torch.float32
        ).to(device)
        mu_for_all_routes, _ = model.encode(all_sequences_tensor)
        embeddings_array: np.ndarray = (
            mu_for_all_routes.cpu().numpy().astype(np.float32)
        )

    return RouteEmbeddingResult(
        routes=list(inference_sequences_pack.routes),
        embeddings=embeddings_array,
        model=model,
        training_report=VAETrainingReport(
            epoch_train_losses=epoch_train_losses,
            epoch_betas=epoch_betas,
            final_test_loss=final_val_loss,
        ),
    )
