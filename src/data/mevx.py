"""Identify MEVx participation and build the MEVx-free market view (``df_mev_eval``).

The source notebook builds two parallel DataFrames:

* ``df_init`` – the raw market including MEVx bids;
* ``df_mev_eval`` – the same auctions with MEVx bids removed and ``WIN_*``
  columns recomputed as if MEVx had not been there.

This module reproduces that transformation bit-for-bit to keep the baseline
metrics identical.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from data.loader import BID_COLUMNS, BID_SUCCESS_COLUMNS

_RAW_MEVX_SENDERS: str = """
0x03145B4c9926C8e7c521B9FC687E58A7b872ACEC
0x50F5183681E240811cC443107ACfc59C7a58EeC5
0x4F7FDa45b8159f7Bb8c3a9044b49810E48A4d9b6
0x6652806662dDF2f8e0C82eAA1853278277d9b243
0xB87811c6B1e9A5A669039EDff784098bC6C2f33e
0xefDED00196A7e967637132E4Bd384a415ee6FaDe
0x1B8b2CA05eAbBF373C322944bBbd03Aa83EA263b
0xAAA11117bcAaaa09347AF093aF09Ae95C095b65b
0xaaa11117532f2F2441483E94d4b974AA4DdFa995
0xaaA1111758b5a05e2AcE36f1e337979AfB4eb67D
0xAAA1111820348e5fBF8E2A2477EbC8460d9E3Feb
0xaAa1111b97bf4B127687C710208Ce944F91c313d
"""
MEVX_SENDER_ADDRESSES: list[str] = [address for address in _RAW_MEVX_SENDERS.split()]

NO_MEVX_BID: int = 999
MIN_TECHNICAL_BID: float = 0.1


def annotate_mevx_participation(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Add ``MEVx_bid``, ``is_MEVx_participation``, ``win_bin``, and profit columns."""

    result: pd.DataFrame = dataframe.copy()

    mevx_bid_indices: list[int] = []
    for _, row in result.iterrows():
        per_row_bids: list[int] = []
        for bid_index in range(1, 5):
            if row[f"BID_{bid_index}_FROM"] in MEVX_SENDER_ADDRESSES:
                per_row_bids.append(bid_index)
        mevx_bid_indices.append(per_row_bids[0] if per_row_bids else NO_MEVX_BID)

    result["MEVx_bid"] = mevx_bid_indices
    result["is_MEVx_participation"] = result["MEVx_bid"] != NO_MEVX_BID

    result["win_bin"] = np.nan
    for bid_index in range(1, 5):
        result.loc[result[f"BID_{bid_index}_SUCCESS"], "win_bin"] = bid_index
    result["win_bin"] = result["win_bin"].astype(int)
    assert result[result["win_bin"].isna()].shape[0] == 0

    unsuccessful_mevx_mask: pd.Series = result["is_MEVx_participation"] & (
        result["MEVx_bid"] > result["win_bin"]
    )
    result = result[~unsuccessful_mevx_mask]

    result["mevx_profit"] = (
        result["is_MEVx_participation"]
        * (result["MEVx_bid"] == result["win_bin"])
        * result["PROFIT"]
    )

    mevx_bribes: list[float] = []
    for _, row in result.iterrows():
        if row["is_MEVx_participation"]:
            winning_index: int = int(row["win_bin"])
            mev_value: float = float(row["MEV"])
            bribe: float = 1 - (mev_value - row[f"BID_{winning_index}"]) / mev_value
            mevx_bribes.append(bribe)
        else:
            mevx_bribes.append(0.0)
    result["mevx_bribe"] = mevx_bribes

    return result


def build_mevx_free_market(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of the dataset with MEVx bids removed and ``WIN_*`` recomputed.

    Logic preserved from the source notebook:

    1. If the MEVx bid was the winner, recompute ``WIN_BID`` as the first
       non-null bid to the right (next price paid by the next bidder).
    2. Shift the remaining bids to the left and clear the tail.
    3. If every MEVx-participation row ends up empty, install a
       :data:`MIN_TECHNICAL_BID` fallback so that invariants hold.
    """

    result: pd.DataFrame = dataframe.copy()
    result[BID_SUCCESS_COLUMNS] = result[BID_SUCCESS_COLUMNS].fillna(False).astype(bool)

    is_mevx_participation: pd.Series = (result["is_MEVx_participation"]) & (
        result["MEVx_bid"].isin([1, 2, 3, 4])
    )

    only_this_bid_won: dict[int, pd.Series] = {}
    for bid_index in (1, 2, 3, 4):
        base_mask = (
            is_mevx_participation
            & (result["MEVx_bid"] == bid_index)
            & result[f"BID_{bid_index}_SUCCESS"]
        )
        other_success_cols: list[str] = [
            column
            for column in BID_SUCCESS_COLUMNS
            if column != f"BID_{bid_index}_SUCCESS"
        ]
        only_this_bid_won[bid_index] = base_mask & ~result[other_success_cols].any(
            axis=1
        )

    mevx_bid_was_winner: pd.Series = pd.Series(False, index=result.index)
    for bid_index in (1, 2, 3, 4):
        mevx_bid_was_winner |= (
            is_mevx_participation
            & (result["MEVx_bid"] == bid_index)
            & result[f"BID_{bid_index}_SUCCESS"]
        )

    for bid_index in (1, 2, 3, 4):
        bid_mask = is_mevx_participation & (result["MEVx_bid"] == bid_index)
        winning_mevx_mask = bid_mask & result[f"BID_{bid_index}_SUCCESS"]
        if not winning_mevx_mask.any():
            continue

        right_bid_cols: list[str] = [
            f"BID_{column_index}" for column_index in range(bid_index + 1, 5)
        ]
        if right_bid_cols:
            next_bid_series = (
                result.loc[winning_mevx_mask, right_bid_cols].bfill(axis=1).iloc[:, 0]
            )
        else:
            next_bid_series = pd.Series(np.nan, index=result.index[winning_mevx_mask])

        result.loc[winning_mevx_mask, "WIN_BID"] = next_bid_series.values
        result.loc[winning_mevx_mask, "WIN_BRIBE"] = (
            result.loc[winning_mevx_mask, "WIN_BID"]
            / result.loc[winning_mevx_mask, "MEV"]
        )
        result.loc[winning_mevx_mask, "PROFIT"] = (
            result.loc[winning_mevx_mask, "MEV"]
            - result.loc[winning_mevx_mask, "WIN_BID"]
        )

    _shift_bids_left(result, is_mevx_participation, only_this_bid_won)

    all_empty_mask: pd.Series = is_mevx_participation & result[BID_COLUMNS].isna().all(
        axis=1
    )
    if all_empty_mask.any():
        result.loc[all_empty_mask, "BID_1"] = MIN_TECHNICAL_BID
        result.loc[all_empty_mask, "BID_1_SUCCESS"] = True
        result.loc[all_empty_mask, ["BID_2", "BID_3", "BID_4"]] = None
        result.loc[
            all_empty_mask, ["BID_2_SUCCESS", "BID_3_SUCCESS", "BID_4_SUCCESS"]
        ] = False

        need_recompute: pd.Series = all_empty_mask & mevx_bid_was_winner
        if need_recompute.any():
            result.loc[need_recompute, "WIN_BID"] = MIN_TECHNICAL_BID
            result.loc[need_recompute, "WIN_BRIBE"] = (
                result.loc[need_recompute, "WIN_BID"]
                / result.loc[need_recompute, "MEV"]
            )
            result.loc[need_recompute, "PROFIT"] = (
                result.loc[need_recompute, "MEV"]
                - result.loc[need_recompute, "WIN_BID"]
            )

    no_success_mask: pd.Series = ~result[BID_SUCCESS_COLUMNS].any(axis=1)
    if no_success_mask.any():
        result.loc[no_success_mask, "BID_1_SUCCESS"] = True
        result.loc[no_success_mask, "BID_1"] = MIN_TECHNICAL_BID
        for bid_index in (2, 3, 4):
            result.loc[no_success_mask, f"BID_{bid_index}"] = np.nan
        result.loc[no_success_mask, "WIN_BID"] = MIN_TECHNICAL_BID
        result.loc[no_success_mask, "WIN_BRIBE"] = (
            result.loc[no_success_mask, "WIN_BID"] / result.loc[no_success_mask, "MEV"]
        )
        result.loc[no_success_mask, "PROFIT"] = (
            result.loc[no_success_mask, "MEV"] - result.loc[no_success_mask, "WIN_BID"]
        )

    assert result[~result[BID_SUCCESS_COLUMNS].any(axis=1)].shape[0] == 0
    return result


def _shift_bids_left(
    dataframe: pd.DataFrame,
    is_mevx_participation: pd.Series,
    only_this_bid_won: dict[int, pd.Series],
) -> None:
    """In-place: remove the MEVx bid column and left-shift the remaining bids."""

    for removed_index, remaining_indices in (
        (1, [2, 3, 4]),
        (2, [1, 3, 4]),
        (3, [1, 2, 4]),
    ):
        mask: pd.Series = is_mevx_participation & (
            dataframe["MEVx_bid"] == removed_index
        )
        if not mask.any():
            continue

        dataframe.loc[mask, ["BID_1", "BID_2", "BID_3"]] = dataframe.loc[
            mask, [f"BID_{index}" for index in remaining_indices]
        ].to_numpy()
        dataframe.loc[mask, "BID_4"] = None
        dataframe.loc[mask, ["BID_1_SUCCESS", "BID_2_SUCCESS", "BID_3_SUCCESS"]] = (
            dataframe.loc[
                mask, [f"BID_{index}_SUCCESS" for index in remaining_indices]
            ].to_numpy()
        )
        dataframe.loc[mask, "BID_4_SUCCESS"] = False

        promoted_mask: pd.Series = (
            only_this_bid_won[removed_index] & dataframe["BID_1"].notna()
            if removed_index == 1
            else (
                only_this_bid_won[removed_index] & dataframe["BID_2"].notna()
                if removed_index == 2
                else only_this_bid_won[removed_index] & dataframe["BID_3"].notna()
            )
        )
        promoted_column: str = f"BID_{removed_index}_SUCCESS"
        dataframe.loc[promoted_mask, promoted_column] = True

    mask_fourth_removed: pd.Series = is_mevx_participation & (
        dataframe["MEVx_bid"] == 4
    )
    if mask_fourth_removed.any():
        dataframe.loc[mask_fourth_removed, "BID_4"] = None
        dataframe.loc[mask_fourth_removed, "BID_4_SUCCESS"] = False
