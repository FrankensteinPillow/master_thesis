"""RL experiment using LSTM-VAE time-series embeddings as route states.

This experiment is a drop-in replacement for ``base_rl``: it inherits the
training and evaluation pipeline from :class:`BaseRLExperiment` and
overrides three things only:

1. ``prepare_data`` — swaps the bag-of-tokens route features for
   LSTM-VAE-derived per-route embeddings (and optionally concatenates the
   two so the policy gets both signals).
2. ``history_policy_kwargs`` — when the history env runs on raw embedding
   slabs, plug in the :class:`HistoryLSTMFeaturesExtractor` to recover the
   sequential structure that flattening would otherwise discard.
3. ``train`` — additionally persists the trained VAE state dict and the
   per-route embedding matrix as run artifacts.

Beyond the standard artifacts produced by the base experiment, this run
also persists ``route_embeddings.npz`` and ``vae_model.pt`` and surfaces
the VAE training report inside ``metrics.json``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch

from agents.feature_extractors import HistoryLSTMFeaturesExtractor
from config import Settings
from data.pipeline import (
    FilteredAtlasFrames,
    build_filtered_atlas_frames,
)
from data.routes import RouteFeatureSet, build_route_features
from data.splits import ExperimentData, split_dataset
from embeddings.pipeline import (
    RouteEmbeddingFeatureSet,
    build_route_embedding_states,
)
from envs.history import BribeBanditWithHistoryEnv
from experiments.base import ExperimentContext, TrainedPolicies
from experiments.base_rl_experiment import BaseRLExperiment

logger: logging.Logger = logging.getLogger(__name__)

ROUTE_EMBEDDINGS_FILENAME: str = "route_embeddings.npz"
VAE_MODEL_FILENAME: str = "vae_model.pt"


class TimeSeriesEmbeddingRLExperiment(BaseRLExperiment):
    """Same training/eval as ``base_rl`` but with LSTM-VAE route embeddings."""

    experiment_type: str = "embedding_rl"

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self._embedding_feature_set: RouteEmbeddingFeatureSet | None = None
        self._bag_of_tokens_dimension: int = 0

    def prepare_data(self) -> ExperimentData:
        frames: FilteredAtlasFrames = build_filtered_atlas_frames(self.settings.data)

        train_index_position: int = int(
            len(frames.df_filtered) * (1.0 - self.settings.data.test_size)
        )
        train_dataframe = frames.df_filtered.iloc[:train_index_position]

        embedding_feature_set: RouteEmbeddingFeatureSet = build_route_embedding_states(
            full_dataframe=frames.df_filtered,
            train_dataframe=train_dataframe,
            settings=self.settings.embedding,
        )
        self._embedding_feature_set = embedding_feature_set

        if self.settings.embedding.concat_with_bag_of_tokens:
            bag_features: RouteFeatureSet = build_route_features(frames.df_filtered)
            self._bag_of_tokens_dimension = bag_features.states.shape[1]
            states: np.ndarray = np.concatenate(
                [bag_features.states, embedding_feature_set.states], axis=1
            ).astype(np.float32)
            logger.info(
                "Concatenated bag-of-tokens (%d) + embeddings (%d) → state dim %d",
                bag_features.states.shape[1],
                embedding_feature_set.states.shape[1],
                states.shape[1],
            )
        else:
            states = embedding_feature_set.states

        experiment_data: ExperimentData = split_dataset(
            df_full=frames.df_filtered,
            df_mev_eval=frames.df_mev_eval_aligned,
            states=states,
            test_size=self.settings.data.test_size,
            random_state=self.settings.data.random_state,
            shuffle=self.settings.data.shuffle_split,
        )
        logger.info(
            "Train rows: %d, Test rows: %d",
            len(experiment_data.df_train),
            len(experiment_data.df_test),
        )
        return experiment_data

    def history_policy_kwargs(
        self, history_train_env: BribeBanditWithHistoryEnv
    ) -> dict[str, Any] | None:
        if not self.settings.history_env.use_lstm_features_extractor:
            return None
        per_step_dimension: int = history_train_env.feature_dimension
        return {
            "features_extractor_class": HistoryLSTMFeaturesExtractor,
            "features_extractor_kwargs": {
                "history_size": history_train_env.history_model,
                "feature_dimension_per_step": per_step_dimension,
                "lstm_hidden_size": (
                    self.settings.history_env.lstm_features_extractor_hidden
                ),
            },
        }

    def train(self, context: ExperimentContext) -> TrainedPolicies:
        self._persist_embedding_artifacts(context)
        return super().train(context)

    def evaluate(
        self, context: ExperimentContext, policies: TrainedPolicies
    ) -> dict[str, Any]:
        metrics: dict[str, Any] = super().evaluate(context, policies)
        if self._embedding_feature_set is not None:
            metrics["embedding_training_report"] = (
                self._embedding_feature_set.training_report_dict
            )
            metrics["embedding_training_report"]["bag_of_tokens_dimension"] = float(
                self._bag_of_tokens_dimension
            )
        return metrics

    def _persist_embedding_artifacts(self, context: ExperimentContext) -> None:
        if self._embedding_feature_set is None:
            raise RuntimeError(
                "Embedding feature set is missing — prepare_data was not called."
            )
        embeddings_path: Path = context.artifacts_dir / ROUTE_EMBEDDINGS_FILENAME
        canonical_routes: list[str] = list(
            self._embedding_feature_set.embedding_by_canonical_route.keys()
        )
        embedding_matrix: np.ndarray = np.stack(
            [
                self._embedding_feature_set.embedding_by_canonical_route[route]
                for route in canonical_routes
            ]
        ).astype(np.float32)
        np.savez(
            embeddings_path,
            canonical_routes=np.array(canonical_routes),
            embeddings=embedding_matrix,
        )
        logger.info("Persisted route embeddings to %s", embeddings_path)

        vae_state_path: Path = context.artifacts_dir / VAE_MODEL_FILENAME
        trained_model = self._embedding_feature_set.trained_vae_model
        torch.save(
            {
                "state_dict": trained_model.state_dict(),
                "input_dimension": trained_model.input_dimension,
                "hidden_dimension": trained_model.hidden_dimension,
                "latent_dimension": trained_model.latent_dimension,
            },
            vae_state_path,
        )
        logger.info("Persisted trained VAE state dict to %s", vae_state_path)
