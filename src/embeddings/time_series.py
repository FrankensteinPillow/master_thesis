"""Per-ROUTE time-series feature engineering and sequence padding.

Two stages:

1. :func:`build_per_route_ts_features` enriches the input dataframe with
   lags, rolling stats, EMA and first-difference columns computed per
   ``ROUTE`` group, then standardises them globally.
2. :func:`pad_sequences_per_route` builds a (n_routes, max_seq_len,
   n_features) tensor by **pre-padding** each route's sequence with zeros so
   that the most recent observation always lands at the end of the LSTM
   input.

The sequence-level outputs are consumed by ``trainer.train_route_embedder``
which fits an LSTM-VAE on top of them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

ROUTE_TOKEN_SEPARATOR: str = "+"
EMPTY_ROUTE_LABEL: str = "EMPTY"
ROUTE_COLUMN: str = "ROUTE"
BID_COLUMNS_FOR_COUNT: list[str] = ["BID_1", "BID_2", "BID_3", "BID_4"]
BIDS_COUNT_COLUMN: str = "BIDS_COUNT"


@dataclass(frozen=True)
class TimeSeriesFeatureSet:
    """Per-row time-series feature dataframe and the names of generated columns."""

    feature_dataframe: pd.DataFrame
    ts_column_names: list[str]


@dataclass(frozen=True)
class PaddedRouteSequences:
    """Padded sequences ready for LSTM-VAE training.

    ``sequences`` has shape ``(n_routes, max_sequence_length, feature_dimension)``
    and is aligned with ``routes`` along axis 0.
    """

    routes: list[str]
    sequences: np.ndarray
    feature_dimension: int


def canonicalize_route(
    route_value: str,
    *,
    unique_only: bool,
    separator: str = ROUTE_TOKEN_SEPARATOR,
    empty_label: str = EMPTY_ROUTE_LABEL,
) -> str:
    """Canonicalise a ROUTE string so semantically equivalent routes share a key.

    The transformation is: split on ``separator`` → strip → drop empties →
    optionally deduplicate → sort → join. With ``unique_only=True`` the
    multiset of tokens is collapsed to a set, matching the notebook's
    research convention (``"V3+V2+V2" → "V2+V3"``).
    """

    tokens: list[str] = [
        token.strip() for token in str(route_value).split(separator) if token.strip()
    ]
    if not tokens:
        return empty_label
    if unique_only:
        tokens = list(set(tokens))
    return separator.join(sorted(tokens))


def add_bids_count_column(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``dataframe`` with an integer ``BIDS_COUNT`` column added."""

    result: pd.DataFrame = dataframe.copy()
    result[BIDS_COUNT_COLUMN] = (
        result[BID_COLUMNS_FOR_COUNT].notna().sum(axis=1).astype(np.float32)
    )
    return result


def _rolling_mean_per_window(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window=window, min_periods=1).mean()


def _rolling_std_per_window(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window=window, min_periods=1).std().fillna(0.0)


def _rolling_max_per_window(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window=window, min_periods=1).max()


def _ema_per_span(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def build_per_route_ts_features(
    dataframe: pd.DataFrame,
    *,
    base_columns: list[str],
    lags: list[int],
    roll_short_window: int,
    roll_long_window: int,
    ema_span: int,
) -> TimeSeriesFeatureSet:
    """Compute per-ROUTE time-series features and standardise them globally.

    For every ``base_columns`` entry the following are produced:
    ``_lag<l>`` for each ``l in lags``;
    ``_roll_mean_<short>``, ``_roll_std_<short>``, ``_roll_max_<short>``;
    ``_roll_mean_<long>``;
    ``_ema_<span>`` and ``_diff1``.

    All NaN values introduced by lagging / diffing are filled with zero, and
    the resulting matrix is standardised with a ``StandardScaler`` fit on the
    whole dataset (mirrors the notebook research).
    """

    has_bids_count_request: bool = (
        BIDS_COUNT_COLUMN in base_columns and BIDS_COUNT_COLUMN not in dataframe.columns
    )
    enriched_dataframe: pd.DataFrame = (
        add_bids_count_column(dataframe) if has_bids_count_request else dataframe.copy()
    )

    grouped = enriched_dataframe.groupby(ROUTE_COLUMN, group_keys=False)
    ts_column_names: list[str] = []

    for column in base_columns:
        if column not in enriched_dataframe.columns:
            raise KeyError(
                f"Base column '{column}' is missing from the input dataframe."
            )

        for lag in lags:
            lag_column: str = f"{column}_lag{lag}"
            enriched_dataframe[lag_column] = grouped[column].shift(lag)
            ts_column_names.append(lag_column)

        roll_mean_short_column: str = f"{column}_roll_mean_{roll_short_window}"
        enriched_dataframe[roll_mean_short_column] = grouped[column].transform(
            lambda series: _rolling_mean_per_window(series, roll_short_window)
        )
        ts_column_names.append(roll_mean_short_column)

        roll_std_short_column: str = f"{column}_roll_std_{roll_short_window}"
        enriched_dataframe[roll_std_short_column] = grouped[column].transform(
            lambda series: _rolling_std_per_window(series, roll_short_window)
        )
        ts_column_names.append(roll_std_short_column)

        roll_max_short_column: str = f"{column}_roll_max_{roll_short_window}"
        enriched_dataframe[roll_max_short_column] = grouped[column].transform(
            lambda series: _rolling_max_per_window(series, roll_short_window)
        )
        ts_column_names.append(roll_max_short_column)

        roll_mean_long_column: str = f"{column}_roll_mean_{roll_long_window}"
        enriched_dataframe[roll_mean_long_column] = grouped[column].transform(
            lambda series: _rolling_mean_per_window(series, roll_long_window)
        )
        ts_column_names.append(roll_mean_long_column)

        ema_column: str = f"{column}_ema_{ema_span}"
        enriched_dataframe[ema_column] = grouped[column].transform(
            lambda series: _ema_per_span(series, ema_span)
        )
        ts_column_names.append(ema_column)

        diff_column: str = f"{column}_diff1"
        enriched_dataframe[diff_column] = grouped[column].diff(1)
        ts_column_names.append(diff_column)

    enriched_dataframe[ts_column_names] = (
        enriched_dataframe[ts_column_names].fillna(0.0).astype(np.float32)
    )

    scaler: StandardScaler = StandardScaler()
    enriched_dataframe[ts_column_names] = scaler.fit_transform(
        enriched_dataframe[ts_column_names].to_numpy()
    ).astype(np.float32)

    return TimeSeriesFeatureSet(
        feature_dataframe=enriched_dataframe,
        ts_column_names=ts_column_names,
    )


def pad_sequences_per_route(
    feature_set: TimeSeriesFeatureSet,
    *,
    max_sequence_length: int | None = None,
    routes_to_include: list[str] | None = None,
) -> PaddedRouteSequences:
    """Pre-pad each ROUTE's sequence with zeros up to the longest route length.

    The pre-padding (zeros at the start) ensures the most recent observations
    land at the very end of the LSTM input — the encoder's final hidden state
    is dominated by the tail of the sequence, so we want the freshest auctions
    there.

    Parameters
    ----------
    max_sequence_length
        If provided, sequences longer than this many rows are truncated to
        their last ``max_sequence_length`` rows. Without it, the unpadded
        length equals the longest route in the dataframe — which can be in
        the tens of thousands for popular routes and dominate VAE training
        cost.
    routes_to_include
        Restrict the produced sequences to this explicit list (useful when
        only train-period routes should feed the VAE). When ``None`` every
        route in the dataframe is included.
    """

    feature_dataframe: pd.DataFrame = feature_set.feature_dataframe
    ts_column_names: list[str] = feature_set.ts_column_names

    available_routes: list[str] = sorted(
        feature_dataframe[ROUTE_COLUMN].unique().tolist()
    )
    if routes_to_include is None:
        routes: list[str] = available_routes
    else:
        available_set: set[str] = set(available_routes)
        routes = [route for route in routes_to_include if route in available_set]

    longest_observed_length: int = int(
        feature_dataframe[ROUTE_COLUMN].value_counts().max()
    )
    effective_max_length: int = (
        min(longest_observed_length, max_sequence_length)
        if max_sequence_length is not None
        else longest_observed_length
    )
    feature_dimension: int = len(ts_column_names)

    sequences: np.ndarray = np.zeros(
        (len(routes), effective_max_length, feature_dimension), dtype=np.float32
    )
    for route_position, route_value in enumerate(routes):
        route_rows: pd.DataFrame = feature_dataframe[
            feature_dataframe[ROUTE_COLUMN] == route_value
        ]
        sequence_array: np.ndarray = route_rows[ts_column_names].to_numpy(
            dtype=np.float32
        )
        if sequence_array.shape[0] > effective_max_length:
            sequence_array = sequence_array[-effective_max_length:]
        sequence_length: int = sequence_array.shape[0]
        sequences[route_position, -sequence_length:, :] = sequence_array

    return PaddedRouteSequences(
        routes=routes,
        sequences=sequences,
        feature_dimension=feature_dimension,
    )
