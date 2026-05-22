"""Feature engineering for the ``ROUTE`` column (bag-of-tokens + basic statistics).

The baseline feature vector combines route-level statistics with a
bag-of-tokens (unigram) representation of the ROUTE column.
:func:`build_route_ngram_features` extends this by appending bigram /
trigram count blocks — used by the ``ngram_route_rl`` experiment.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class RouteFeatureSet:
    """Container for the computed feature matrix and the n-gram vocabulary."""

    states: np.ndarray
    all_tokens: list[str]


BASE_FEATURE_NAMES: list[str] = [
    "route_len",
    "route_unique_cnt",
    "consec_repeats",
    "route_freq",
]

ROUTE_TOKEN_SEPARATOR: str = "+"

NGram = tuple[str, ...]


def _tokenize_route(route_str: str) -> list[str]:
    return [
        token.strip()
        for token in route_str.split(ROUTE_TOKEN_SEPARATOR)
        if token.strip()
    ]


def _enumerate_ngrams(tokens: list[str], ngram_size: int) -> list[NGram]:
    if ngram_size <= 0:
        raise ValueError(f"ngram_size must be positive, got {ngram_size}")
    if len(tokens) < ngram_size:
        return []
    return [
        tuple(tokens[start : start + ngram_size])
        for start in range(len(tokens) - ngram_size + 1)
    ]


def _format_ngram_feature_name(ngram: NGram, ngram_size: int) -> str:
    joined_tokens: str = ROUTE_TOKEN_SEPARATOR.join(ngram)
    return f"cnt_n{ngram_size}_{joined_tokens}"


def _select_routes_series(dataframe: pd.DataFrame) -> pd.Series:
    with_string_route: pd.DataFrame = dataframe[
        dataframe["ROUTE"].apply(lambda value: isinstance(value, str))
    ]
    return with_string_route["ROUTE"].fillna("").astype(str)


def build_route_features(dataframe: pd.DataFrame) -> RouteFeatureSet:
    """Compute per-row route features consistent with ``explain_route_features``.

    The feature vector layout is ``[route_len, route_unique_cnt, consec_repeats,
    route_freq, cnt_<token_1>, ..., cnt_<token_N>]``. ``route_freq`` is kept at
    ``0.0`` to match the notebook's implementation.
    """

    routes: pd.Series = _select_routes_series(dataframe)

    all_tokens: list[str] = sorted(set("+".join(routes).split("+")))

    feature_rows: list[np.ndarray] = []
    number_of_base_features: int = len(BASE_FEATURE_NAMES)
    number_of_tokens: int = len(all_tokens)
    feature_vector_size: int = number_of_base_features + number_of_tokens

    token_to_position: dict[str, int] = {
        token: number_of_base_features + position
        for position, token in enumerate(all_tokens)
    }

    for route_value in routes:
        tokens: list[str] = _tokenize_route(route_value)
        feature_vector: np.ndarray = np.zeros(feature_vector_size, dtype=np.float32)
        feature_vector[0] = float(len(tokens))
        feature_vector[1] = float(len(set(tokens)))
        feature_vector[2] = float(
            sum(
                1
                for index in range(len(tokens) - 1)
                if tokens[index] == tokens[index + 1]
            )
        )
        # feature_vector[3] stays at 0.0 by design (matches notebook behaviour)
        for token in tokens:
            token_position: int | None = token_to_position.get(token)
            if token_position is not None:
                feature_vector[token_position] += 1.0
        feature_rows.append(feature_vector)

    states: np.ndarray = np.stack(feature_rows).astype(np.float32)
    return RouteFeatureSet(states=states, all_tokens=all_tokens)


def build_route_ngram_features(
    dataframe: pd.DataFrame,
    extra_ngram_sizes: list[int],
) -> RouteFeatureSet:
    """Return base route features with extra n-gram count blocks appended.

    The feature matrix starts with the exact output of
    :func:`build_route_features` (route statistics + unigram bag-of-tokens)
    and then appends one block of count features per value in
    ``extra_ngram_sizes`` (e.g. ``[2, 3]`` → bigram block, then trigram
    block). Each n-gram vocabulary is built from the same rows and uses
    stripped / non-empty tokens (see :func:`_tokenize_route`).
    """

    if not extra_ngram_sizes:
        raise ValueError(
            "extra_ngram_sizes must contain at least one n-gram size; "
            "use build_route_features for unigrams-only features"
        )
    for ngram_size in extra_ngram_sizes:
        if ngram_size < 2:
            raise ValueError(
                f"extra_ngram_sizes must contain values >= 2, got {extra_ngram_sizes}"
            )

    base_feature_set: RouteFeatureSet = build_route_features(dataframe)

    routes: pd.Series = _select_routes_series(dataframe)
    tokenized_routes: list[list[str]] = [_tokenize_route(route) for route in routes]

    ordered_ngram_sizes: list[int] = sorted(set(extra_ngram_sizes))

    extra_feature_blocks: list[np.ndarray] = []
    extra_feature_names: list[str] = []
    for ngram_size in ordered_ngram_sizes:
        vocabulary: list[NGram] = _collect_ngram_vocabulary(
            tokenized_routes, ngram_size
        )
        position_by_ngram: dict[NGram, int] = {
            ngram: position for position, ngram in enumerate(vocabulary)
        }
        number_of_rows: int = len(tokenized_routes)
        feature_block: np.ndarray = np.zeros(
            (number_of_rows, len(vocabulary)), dtype=np.float32
        )
        for row_index, tokens in enumerate(tokenized_routes):
            for ngram in _enumerate_ngrams(tokens, ngram_size):
                feature_block[row_index, position_by_ngram[ngram]] += 1.0
        extra_feature_blocks.append(feature_block)
        extra_feature_names.extend(
            _format_ngram_feature_name(ngram, ngram_size) for ngram in vocabulary
        )

    states: np.ndarray = np.concatenate(
        [base_feature_set.states, *extra_feature_blocks], axis=1
    ).astype(np.float32)
    all_tokens: list[str] = list(base_feature_set.all_tokens) + extra_feature_names
    return RouteFeatureSet(states=states, all_tokens=all_tokens)


def _collect_ngram_vocabulary(
    tokenized_routes: list[list[str]], ngram_size: int
) -> list[NGram]:
    seen_ngrams: set[NGram] = set()
    for tokens in tokenized_routes:
        seen_ngrams.update(_enumerate_ngrams(tokens, ngram_size))
    return sorted(seen_ngrams)
