"""Glue: filtered atlas dataframe → per-row LSTM-VAE embedding states.

This is the orchestrator the experiments call. It performs ROUTE
canonicalisation, computes per-ROUTE time-series features, trains the
LSTM-VAE on padded sequences derived from the **train rows only**, and
then encodes every route in the dataframe so each row in the experiment's
input gets an embedding (test-only routes get encoded with the same
trained model — no leakage from test patterns into the training signal).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from config import EmbeddingSettings
from embeddings.time_series import (
    PaddedRouteSequences,
    ROUTE_COLUMN,
    TimeSeriesFeatureSet,
    add_bids_count_column,
    build_per_route_ts_features,
    canonicalize_route,
    pad_sequences_per_route,
)
from embeddings.trainer import (
    RouteEmbeddingResult,
    train_route_embedder,
)
from embeddings.vae_model import LSTMVariationalAutoencoder

CANONICAL_ROUTE_COLUMN: str = "ROUTE_canonical"

EmbeddingTrainingReportDict = dict[str, float | list[float]]

logger: logging.Logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RouteEmbeddingFeatureSet:
    """Per-row embedding states + the per-canonical-route lookup table.

    ``trained_vae_model`` is kept on the dataclass so the experiment can
    persist its state dict alongside the other artifacts.
    """

    states: np.ndarray
    embedding_by_canonical_route: dict[str, np.ndarray]
    canonical_route_per_row: np.ndarray
    training_report_dict: EmbeddingTrainingReportDict
    trained_vae_model: LSTMVariationalAutoencoder


def _canonicalise_route_column(
    dataframe: pd.DataFrame, *, unique_only: bool
) -> pd.DataFrame:
    """Return a copy of ``dataframe`` with the canonical-route column added."""

    result: pd.DataFrame = dataframe.copy()
    result[CANONICAL_ROUTE_COLUMN] = result[ROUTE_COLUMN].apply(
        lambda value: canonicalize_route(value, unique_only=unique_only)
    )
    return result


def _build_inference_dataframe(canonical_dataframe: pd.DataFrame) -> pd.DataFrame:
    """Replace the ROUTE column with its canonical version + add BIDS_COUNT.

    The TS-feature builder groups by ROUTE; we want it to group by the
    canonical key so semantically equivalent routes share a sequence.
    """

    result: pd.DataFrame = canonical_dataframe.copy()
    result[ROUTE_COLUMN] = result[CANONICAL_ROUTE_COLUMN]
    return add_bids_count_column(result)


def build_route_embedding_states(
    full_dataframe: pd.DataFrame,
    train_dataframe: pd.DataFrame,
    settings: EmbeddingSettings,
) -> RouteEmbeddingFeatureSet:
    """Compute per-route LSTM-VAE embeddings and align them back to the rows.

    Parameters
    ----------
    full_dataframe
        The post-filter df produced by the data pipeline. Embeddings are
        produced for every row in this df, in its original order.
    train_dataframe
        Subset of ``full_dataframe`` corresponding to the chronological
        training period. The VAE is fit only on these rows. When
        ``settings.train_only_routes`` is False the VAE falls back to
        training on the full dataframe (the original notebook behaviour),
        which leaks test-period patterns into the encoder.
    """

    canonical_full: pd.DataFrame = _canonicalise_route_column(
        full_dataframe, unique_only=settings.canonicalize_unique_only
    )
    inference_input: pd.DataFrame = _build_inference_dataframe(canonical_full)

    inference_feature_set: TimeSeriesFeatureSet = build_per_route_ts_features(
        inference_input,
        base_columns=list(settings.base_columns),
        lags=list(settings.lags),
        roll_short_window=settings.roll_short_window,
        roll_long_window=settings.roll_long_window,
        ema_span=settings.ema_span,
    )
    inference_sequences_pack: PaddedRouteSequences = pad_sequences_per_route(
        inference_feature_set,
        max_sequence_length=settings.max_sequence_length,
    )

    if settings.train_only_routes:
        canonical_train: pd.DataFrame = _canonicalise_route_column(
            train_dataframe, unique_only=settings.canonicalize_unique_only
        )
        train_canonical_routes: list[str] = sorted(
            canonical_train[CANONICAL_ROUTE_COLUMN].unique().tolist()
        )
        train_sequences_pack: PaddedRouteSequences = pad_sequences_per_route(
            inference_feature_set,
            max_sequence_length=settings.max_sequence_length,
            routes_to_include=train_canonical_routes,
        )
    else:
        train_sequences_pack = inference_sequences_pack

    embedder_result: RouteEmbeddingResult = train_route_embedder(
        train_sequences_pack=train_sequences_pack,
        inference_sequences_pack=inference_sequences_pack,
        settings=settings,
    )

    embedding_by_canonical_route: dict[str, np.ndarray] = {
        canonical_route: embedder_result.embeddings[route_position]
        for route_position, canonical_route in enumerate(embedder_result.routes)
    }

    canonical_route_per_row: np.ndarray = canonical_full[
        CANONICAL_ROUTE_COLUMN
    ].to_numpy()

    fallback_embedding: np.ndarray = embedder_result.embeddings.mean(
        axis=0, dtype=np.float32
    )
    states: np.ndarray = np.stack(
        [
            embedding_by_canonical_route.get(canonical_route, fallback_embedding)
            for canonical_route in canonical_route_per_row
        ]
    ).astype(np.float32)

    training_report_dict: EmbeddingTrainingReportDict = {
        "epoch_train_losses": embedder_result.training_report.epoch_train_losses,
        "epoch_betas": embedder_result.training_report.epoch_betas,
        "final_test_loss": embedder_result.training_report.final_test_loss,
        "latent_dimension": float(embedder_result.embeddings.shape[1]),
        "number_of_routes": float(len(embedder_result.routes)),
        "number_of_train_routes": float(len(train_sequences_pack.routes)),
        "max_sequence_length_used": float(train_sequences_pack.sequences.shape[1]),
    }

    logger.info(
        "Built embedding feature matrix: states.shape=%s, n_routes=%d, "
        "train_routes=%d, latent_dim=%d, seq_len=%d",
        states.shape,
        len(embedder_result.routes),
        len(train_sequences_pack.routes),
        embedder_result.embeddings.shape[1],
        train_sequences_pack.sequences.shape[1],
    )

    return RouteEmbeddingFeatureSet(
        states=states,
        embedding_by_canonical_route=embedding_by_canonical_route,
        canonical_route_per_row=canonical_route_per_row,
        training_report_dict=training_report_dict,
        trained_vae_model=embedder_result.model,
    )
