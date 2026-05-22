"""Compute the second-price + delta target used as the training threshold."""

from __future__ import annotations

import numpy as np
import pandas as pd

from data.loader import BID_SUCCESS_COLUMNS


def compute_second_price_target(
    dataframe: pd.DataFrame, target_delta: float
) -> pd.DataFrame:
    """Add ``WIN_BID_v2``, ``PROFIT_v2``, ``WIN_BRIBE_v2`` columns.

    ``WIN_BID_v2`` is the price of the bid directly beneath the winner plus
    ``target_delta``. When several ``BID_x_SUCCESS`` flags are set, the larger
    ``x`` wins (matches notebook behaviour).
    """

    result: pd.DataFrame = dataframe.copy()
    result["WIN_BID_v2"] = np.nan
    for bid_index in range(1, 4):
        success_mask: pd.Series = (
            result[f"BID_{bid_index}_SUCCESS"].fillna(False).astype(bool)
        )
        result.loc[success_mask, "WIN_BID_v2"] = (
            result.loc[success_mask, f"BID_{bid_index + 1}"].astype(float)
            + target_delta
        )
    result["WIN_BID_v2"] = result["WIN_BID_v2"].fillna(target_delta)
    result["PROFIT_v2"] = result["MEV"] - result["WIN_BID_v2"]
    result["WIN_BRIBE_v2"] = result["WIN_BID_v2"] / result["MEV"]
    return result


def filter_training_rows(
    dataframe: pd.DataFrame,
    profit_upper_limit: float,
    top_tail_frac: float = 1.0,
) -> pd.DataFrame:
    """Drop rows with degenerate profit / bribe values (matches notebook filter).

    When ``top_tail_frac < 1.0``, additionally retain only the top fraction of
    rows by ``MEV`` (after the basic quality filter). The cutoff is computed
    on the post-filter MEV distribution so that degenerate rows do not bias
    the threshold. ``top_tail_frac=1.0`` keeps every row.
    """

    assert set(BID_SUCCESS_COLUMNS).issubset(dataframe.columns)
    if not (0.0 < top_tail_frac <= 1.0):
        raise ValueError(f"top_tail_frac must be in (0, 1], got {top_tail_frac}")

    mask_keep: pd.Series = (
        (dataframe["PROFIT_v2"] < profit_upper_limit)
        & (dataframe["PROFIT_v2"] > 0)
        & (dataframe["WIN_BRIBE_v2"] > 0)
        & (dataframe["WIN_BRIBE_v2"] < 1)
        & (dataframe["PROFIT"] > 0)
    )
    filtered: pd.DataFrame = dataframe[mask_keep]
    if top_tail_frac < 1.0:
        mev_values: np.ndarray = filtered["MEV"].astype(float).to_numpy()
        if mev_values.size == 0:
            return filtered
        mev_cutoff: float = float(np.quantile(mev_values, 1.0 - top_tail_frac))
        filtered = filtered[filtered["MEV"].astype(float) >= mev_cutoff]
    return filtered
