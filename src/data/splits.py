"""Train / test split that carries MEVx evaluation series along the same row axis."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


@dataclass(frozen=True)
class SplitArrays:
    """Per-split tensors packed so environments can consume them directly."""

    states: np.ndarray
    win_bribe: np.ndarray
    win_bribe_v2: np.ndarray
    mevs: np.ndarray
    win_bribe_mevx: np.ndarray
    is_mevx: np.ndarray
    mevx_profit: np.ndarray
    mevx_bribe: np.ndarray


@dataclass(frozen=True)
class ExperimentData:
    """Everything a downstream experiment needs after data preparation."""

    df_full: pd.DataFrame
    df_mev_eval: pd.DataFrame
    df_train: pd.DataFrame
    df_test: pd.DataFrame
    train: SplitArrays
    test: SplitArrays


def split_dataset(
    df_full: pd.DataFrame,
    df_mev_eval: pd.DataFrame,
    states: np.ndarray,
    test_size: float,
    random_state: int,
    shuffle: bool,
) -> ExperimentData:
    """Chronological train/test split preserving alignment with ``df_mev_eval``.

    Because the notebook uses ``shuffle=False`` with the already time-sorted
    dataset, the split is a strict temporal prefix/suffix.
    """

    df_train, df_test, states_train, states_test = train_test_split(
        df_full,
        states,
        test_size=test_size,
        random_state=random_state,
        shuffle=shuffle,
    )

    train_arrays: SplitArrays = _pack_split(df_train, df_mev_eval, states_train)
    test_arrays: SplitArrays = _pack_split(df_test, df_mev_eval, states_test)

    return ExperimentData(
        df_full=df_full,
        df_mev_eval=df_mev_eval,
        df_train=df_train,
        df_test=df_test,
        train=train_arrays,
        test=test_arrays,
    )


def _pack_split(
    df_split: pd.DataFrame, df_mev_eval: pd.DataFrame, states_split: np.ndarray
) -> SplitArrays:
    aligned_eval: pd.DataFrame = df_mev_eval.loc[df_split.index]
    return SplitArrays(
        states=states_split.astype(np.float32),
        win_bribe=df_split["WIN_BRIBE"].to_numpy(dtype=np.float32),
        win_bribe_v2=df_split["WIN_BRIBE_v2"].to_numpy(dtype=np.float32),
        mevs=df_split["MEV"].to_numpy(dtype=np.float32),
        win_bribe_mevx=aligned_eval["WIN_BRIBE"].to_numpy(dtype=np.float32),
        is_mevx=aligned_eval["is_MEVx_participation"].to_numpy(dtype=bool),
        mevx_profit=aligned_eval["mevx_profit"].to_numpy(dtype=np.float32),
        mevx_bribe=aligned_eval["mevx_bribe"].to_numpy(dtype=np.float32),
    )
