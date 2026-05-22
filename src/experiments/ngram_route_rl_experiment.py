"""RL experiment that enriches ``base_rl`` features with bigrams and trigrams.

This experiment reuses the entire ``base_rl`` training and evaluation
pipeline and only overrides :meth:`prepare_data`: instead of the default
unigram bag-of-tokens ROUTE features, the per-row state vector is
extended with additional n-gram count blocks (bigrams and trigrams by
default, configurable via :class:`NGramRouteSettings`).
"""

from __future__ import annotations

import logging

from config import Settings
from data.pipeline import (
    FilteredAtlasFrames,
    build_filtered_atlas_frames,
)
from data.routes import RouteFeatureSet, build_route_ngram_features
from data.splits import ExperimentData, split_dataset
from experiments.base_rl_experiment import BaseRLExperiment

logger: logging.Logger = logging.getLogger(__name__)


class NGramRouteRLExperiment(BaseRLExperiment):
    """base_rl flow with bigram + trigram ROUTE features appended to the state."""

    experiment_type: str = "ngram_route_rl"

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)

    def prepare_data(self) -> ExperimentData:
        frames: FilteredAtlasFrames = build_filtered_atlas_frames(self.settings.data)

        extra_ngram_sizes: list[int] = list(self.settings.ngram_route.extra_ngram_sizes)
        feature_set: RouteFeatureSet = build_route_ngram_features(
            dataframe=frames.df_filtered,
            extra_ngram_sizes=extra_ngram_sizes,
        )
        logger.info(
            "Route n-gram feature matrix: shape=%s, vocabulary=%d, extra_ngram_sizes=%s",
            feature_set.states.shape,
            len(feature_set.all_tokens),
            extra_ngram_sizes,
        )

        experiment_data: ExperimentData = split_dataset(
            df_full=frames.df_filtered,
            df_mev_eval=frames.df_mev_eval_aligned,
            states=feature_set.states,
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
