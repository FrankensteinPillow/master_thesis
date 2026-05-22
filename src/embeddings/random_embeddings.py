"""On-the-fly random per-route embeddings used by ``random_embeddings_rl``.

For every canonical route found in the filtered atlas dataframe we
sample a fresh vector of the configured ``latent_dim``. The sampler
rejects components whose absolute value falls below
``min_abs_component_value`` and resamples them, so each returned
embedding is guaranteed to have no numerically-zero coordinate — the
motivation being that a pure zero coordinate would degenerate the
``W·embedding`` projection on that axis and defeat the point of the
control experiment.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from embeddings.time_series import ROUTE_COLUMN, canonicalize_route

RandomDistribution = Literal["normal", "uniform"]

logger: logging.Logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RandomEmbeddingStates:
    """Row-aligned random embedding matrix plus the per-route lookup table."""

    states: np.ndarray
    embedding_by_canonical_route: dict[str, np.ndarray]
    canonical_route_per_row: np.ndarray


def build_random_embedding_states(
    *,
    dataframe: pd.DataFrame,
    latent_dim: int,
    rng: np.random.Generator,
    distribution: RandomDistribution,
    min_abs_component_value: float,
    max_resample_attempts: int,
    canonicalize_unique_only: bool,
) -> RandomEmbeddingStates:
    """Sample an independent non-zero random vector per canonical route.

    ``dataframe`` must already be the filtered atlas dataframe: we derive
    the canonical route for every row, deduplicate to get the set of
    unique routes, and draw one random vector per route. Rows are then
    aligned to their route's vector.
    """

    canonical_route_per_row: np.ndarray = (
        dataframe[ROUTE_COLUMN]
        .apply(
            lambda value: canonicalize_route(
                value, unique_only=canonicalize_unique_only
            )
        )
        .to_numpy()
    )

    unique_canonical_routes: list[str] = sorted(set(canonical_route_per_row.tolist()))

    embedding_by_canonical_route: dict[str, np.ndarray] = {
        route: _sample_nonzero_vector(
            dimension=latent_dim,
            rng=rng,
            distribution=distribution,
            min_abs_component_value=min_abs_component_value,
            max_resample_attempts=max_resample_attempts,
        )
        for route in unique_canonical_routes
    }

    states: np.ndarray = np.stack(
        [
            embedding_by_canonical_route[canonical_route]
            for canonical_route in canonical_route_per_row
        ]
    ).astype(np.float32)

    logger.info(
        "Built random embedding matrix: states.shape=%s, unique_routes=%d, "
        "latent_dim=%d, distribution=%s",
        states.shape,
        len(unique_canonical_routes),
        latent_dim,
        distribution,
    )

    return RandomEmbeddingStates(
        states=states,
        embedding_by_canonical_route=embedding_by_canonical_route,
        canonical_route_per_row=canonical_route_per_row,
    )


def _sample_nonzero_vector(
    *,
    dimension: int,
    rng: np.random.Generator,
    distribution: RandomDistribution,
    min_abs_component_value: float,
    max_resample_attempts: int,
) -> np.ndarray:
    """Sample a vector of ``dimension`` from the chosen distribution, rejecting
    components with absolute value below ``min_abs_component_value``.

    Each weak component is resampled up to ``max_resample_attempts``
    times. If every attempt still falls inside the deadzone we raise —
    that would indicate a misconfiguration (e.g. ``min_abs_component_value``
    bigger than the distribution's typical scale), and silently writing a
    near-zero coordinate would contradict the experiment's contract.
    """

    vector: np.ndarray = _draw(rng=rng, size=dimension, distribution=distribution)
    deadzone_positions: np.ndarray = np.flatnonzero(
        np.abs(vector) < min_abs_component_value
    )
    for position in deadzone_positions:
        replacement_found: bool = False
        for _ in range(max_resample_attempts):
            candidate: float = float(
                _draw(rng=rng, size=1, distribution=distribution)[0]
            )
            if abs(candidate) >= min_abs_component_value:
                vector[position] = candidate
                replacement_found = True
                break
        if not replacement_found:
            raise RuntimeError(
                "Failed to sample a non-zero component after "
                f"{max_resample_attempts} attempts "
                f"(distribution={distribution}, threshold={min_abs_component_value})."
            )
    return vector.astype(np.float32)


def _draw(
    *, rng: np.random.Generator, size: int, distribution: RandomDistribution
) -> np.ndarray:
    if distribution == "normal":
        return rng.standard_normal(size=size)
    if distribution == "uniform":
        return rng.uniform(low=-1.0, high=1.0, size=size)
    raise ValueError(f"Unknown distribution: {distribution}")
