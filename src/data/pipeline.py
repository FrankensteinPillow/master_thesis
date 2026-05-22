"""Orchestrate the full data pipeline: raw Excel → MEVx view → features → split."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import pandas as pd

from config import DataSettings
from data.loader import load_raw_dataset
from data.mevx import (
    annotate_mevx_participation,
    build_mevx_free_market,
)
from data.routes import RouteFeatureSet, build_route_features
from data.splits import ExperimentData, split_dataset
from data.target import (
    compute_second_price_target,
    filter_training_rows,
)

logger: logging.Logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FilteredAtlasFrames:
    """Cleaned + filtered atlas dataframe paired with its MEVx-free counterpart.

    Both frames share the same row index, ready to be sliced together by the
    train/test splitter.
    """

    df_filtered: pd.DataFrame
    df_mev_eval_aligned: pd.DataFrame


def build_filtered_atlas_frames(settings: DataSettings) -> FilteredAtlasFrames:
    """Run loading + MEVx annotation + target + profit filter; return cleaned dfs.

    Pulled out of :func:`prepare_experiment_data` so alternative state
    builders (bag-of-tokens, time-series embeddings, …) can share the
    expensive raw-data preparation.
    """

    logger.info(
        "Loading dataset from %s (sheet=%s)", settings.file_path, settings.sheet_name
    )
    df_raw = load_raw_dataset(
        file_path=settings.file_path, sheet_name=settings.sheet_name
    )
    logger.info("Raw rows after initial filter: %d", len(df_raw))

    df_annotated = annotate_mevx_participation(df_raw)
    logger.info(
        "MEVx-annotated rows: %d (of which %d participate)",
        len(df_annotated),
        int(df_annotated["is_MEVx_participation"].sum()),
    )

    df_mev_eval = build_mevx_free_market(df_annotated)

    df_with_target = compute_second_price_target(
        df_annotated, target_delta=settings.target_delta
    )
    logger.info("Rows before profit filter: %d", len(df_with_target))
    df_filtered = filter_training_rows(
        df_with_target,
        profit_upper_limit=settings.profit_upper_limit,
        top_tail_frac=settings.top_tail_frac,
    )
    logger.info("Rows after profit filter: %d", len(df_filtered))

    df_mev_eval_aligned = df_mev_eval.loc[df_filtered.index]
    return FilteredAtlasFrames(
        df_filtered=df_filtered, df_mev_eval_aligned=df_mev_eval_aligned
    )


def prepare_experiment_data(settings: DataSettings) -> ExperimentData:
    """Bag-of-tokens route features + chronological split."""

    frames: FilteredAtlasFrames = build_filtered_atlas_frames(settings)

    feature_set: RouteFeatureSet = build_route_features(frames.df_filtered)
    logger.info(
        "Route feature matrix: shape=%s, tokens=%d",
        feature_set.states.shape,
        len(feature_set.all_tokens),
    )

    experiment_data: ExperimentData = split_dataset(
        df_full=frames.df_filtered,
        df_mev_eval=frames.df_mev_eval_aligned,
        states=feature_set.states,
        test_size=settings.test_size,
        random_state=settings.random_state,
        shuffle=settings.shuffle_split,
    )
    logger.info(
        "Train rows: %d, Test rows: %d",
        len(experiment_data.df_train),
        len(experiment_data.df_test),
    )
    return experiment_data
