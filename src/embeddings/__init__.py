"""LSTM-VAE time-series embeddings for routes.

Pipeline overview:

1. ``time_series.canonicalize_route`` collapses ROUTE strings into a stable
   key (e.g. ``"V3+V2+V2"`` → ``"V2+V3"``).
2. ``time_series.build_per_route_ts_features`` engineers per-ROUTE
   time-series features (lags, rolling stats, EMA, first differences).
3. ``time_series.pad_sequences_per_route`` pre-pads sequences so the freshest
   observations land at the end of the LSTM input.
4. ``trainer.train_route_embedder`` fits an LSTM-VAE on the padded sequences
   and returns one latent vector per ROUTE.
5. ``pipeline.build_route_embedding_states`` glues the above together and
   broadcasts the per-ROUTE embeddings back to per-row state vectors.
"""

from embeddings.online_autoencoder import (
    AutoencoderStepMetrics,
    OnlineAutoencoderTrainingReport,
    beta_for_rollout,
    reshape_history_observation_batch,
    reshape_history_observation_tensor,
    resolve_torch_device,
    train_autoencoder_batch,
)
from embeddings.pipeline import (
    RouteEmbeddingFeatureSet,
    build_route_embedding_states,
)
from embeddings.time_series import (
    PaddedRouteSequences,
    TimeSeriesFeatureSet,
    add_bids_count_column,
    build_per_route_ts_features,
    canonicalize_route,
    pad_sequences_per_route,
)
from embeddings.trainer import (
    RouteEmbeddingResult,
    VAETrainingReport,
    train_route_embedder,
)
from embeddings.vae_model import (
    LSTMVariationalAutoencoder,
    VAELossBreakdown,
    compute_vae_loss,
)

__all__: list[str] = [
    "AutoencoderStepMetrics",
    "OnlineAutoencoderTrainingReport",
    "beta_for_rollout",
    "reshape_history_observation_batch",
    "reshape_history_observation_tensor",
    "resolve_torch_device",
    "train_autoencoder_batch",
    "PaddedRouteSequences",
    "TimeSeriesFeatureSet",
    "add_bids_count_column",
    "build_per_route_ts_features",
    "canonicalize_route",
    "pad_sequences_per_route",
    "RouteEmbeddingResult",
    "VAETrainingReport",
    "train_route_embedder",
    "LSTMVariationalAutoencoder",
    "VAELossBreakdown",
    "compute_vae_loss",
    "RouteEmbeddingFeatureSet",
    "build_route_embedding_states",
]
