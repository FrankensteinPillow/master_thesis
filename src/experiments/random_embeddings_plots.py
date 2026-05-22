"""Distribution plot for the random-embeddings control experiment.

Renders a side-by-side box-plot of the main per-iteration scalars
(stateless v2 profit-captured % + stateless MEVx-vs-realized capture %,
history v2 mean profit-captured % + history MEVx mean profit-captured %)
across the 50 iterations. When an ``embedding_rl`` reference run is
configured the same scalars from that single-run baseline are overlaid
as horizontal reference lines, so it is immediately visible whether the
distributions of the random-embedding metrics straddle, exceed, or
trail the learned-embedding baseline.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402 (must come after use())
import numpy as np  # noqa: E402

PLOT_STYLE: dict[str, float | str] = {
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linewidth": 0.6,
    "savefig.bbox": "tight",
}


@dataclass(frozen=True)
class MetricBoxConfig:
    """Which per-iteration scalar to box-plot and how to label it."""

    label: str
    family: str
    variant: str
    scalar: str


BOX_PLOT_METRICS: list[MetricBoxConfig] = [
    MetricBoxConfig(
        label="stateless v2\nprofit captured %",
        family="stateless_eval",
        variant="v2",
        scalar="profit_captured_pct",
    ),
    MetricBoxConfig(
        label="stateless MEVx\nprofit captured %",
        family="stateless_eval",
        variant="mevx_vs_realized",
        scalar="profit_captured_pct",
    ),
    MetricBoxConfig(
        label="history v2\nprofit captured %",
        family="history_mc_eval",
        variant="v2",
        scalar="profit_captured_pct",
    ),
    MetricBoxConfig(
        label="history MEVx\nprofit captured %",
        family="history_mc_eval",
        variant="mevx",
        scalar="profit_captured_pct",
    ),
]


@dataclass(frozen=True)
class RandomEmbeddingsDistributionPlotResult:
    pdf_path: Path
    png_path: Path
    metric_labels: list[str]
    per_metric_values: list[list[float]]
    reference_values: list[float | None]

    def as_dict(self) -> dict[str, Any]:
        return {
            "pdf_path": str(self.pdf_path),
            "png_path": str(self.png_path),
            "metric_labels": list(self.metric_labels),
            "per_metric_values": [list(values) for values in self.per_metric_values],
            "reference_values": [
                (None if value is None else float(value))
                for value in self.reference_values
            ],
        }


logger: logging.Logger = logging.getLogger(__name__)


def plot_random_embeddings_distribution(
    *,
    per_iteration_metrics: list[dict[str, Any]],
    reference_metrics: dict[str, Any] | None,
    output_basename: Path,
    plots_dpi: int,
) -> RandomEmbeddingsDistributionPlotResult:
    """Render a box-plot of the chosen metrics over all iterations."""

    plt.rcParams.update(PLOT_STYLE)

    per_metric_values: list[list[float]] = []
    reference_values: list[float | None] = []
    displayed_labels: list[str] = []
    for config in BOX_PLOT_METRICS:
        values: list[float] = _collect_metric_values(
            per_iteration_metrics=per_iteration_metrics, config=config
        )
        if not values:
            logger.info(
                "Metric %s.%s.%s had no finite values — skipping",
                config.family,
                config.variant,
                config.scalar,
            )
            continue
        per_metric_values.append(values)
        reference_values.append(
            _extract_reference_value(reference_metrics=reference_metrics, config=config)
        )
        displayed_labels.append(config.label)

    figure, axes = plt.subplots(figsize=(7.5, 3.8))
    axes.minorticks_on()
    axes.grid(True, which="major", linewidth=0.6, alpha=0.30)
    axes.grid(True, which="minor", linewidth=0.3, alpha=0.20)

    if per_metric_values:
        positions: np.ndarray = np.arange(1, len(per_metric_values) + 1)
        axes.boxplot(
            per_metric_values,
            positions=positions.tolist(),
            widths=0.55,
            showmeans=True,
            meanline=True,
        )
        for position, values in zip(positions, per_metric_values):
            scatter_positions: np.ndarray = np.full_like(
                np.asarray(values, dtype=np.float64), fill_value=float(position)
            )
            jitter: np.ndarray = np.random.default_rng(seed=0).uniform(
                low=-0.12, high=0.12, size=scatter_positions.shape
            )
            axes.scatter(
                scatter_positions + jitter,
                values,
                s=8,
                alpha=0.5,
                color="tab:blue",
            )
        for position, reference_value in zip(positions, reference_values):
            if reference_value is None:
                continue
            axes.plot(
                [float(position) - 0.45, float(position) + 0.45],
                [reference_value, reference_value],
                color="tab:red",
                linestyle="--",
                linewidth=1.3,
                label="embedding_rl reference" if position == positions[0] else None,
            )
        axes.set_xticks(positions.tolist())
        axes.set_xticklabels(displayed_labels)
        axes.set_ylabel("Metric value")
        axes.set_title(
            f"random_embeddings_rl — distribution across "
            f"{len(per_iteration_metrics)} iterations"
        )
        if any(value is not None for value in reference_values):
            handles, labels = axes.get_legend_handles_labels()
            if labels:
                axes.legend(handles=handles, labels=labels, loc="best", frameon=True)
    else:
        axes.text(
            0.5,
            0.5,
            "No finite metric values to plot",
            ha="center",
            va="center",
            transform=axes.transAxes,
        )

    figure.tight_layout()
    pdf_path: Path = output_basename.with_suffix(".pdf")
    png_path: Path = output_basename.with_suffix(".png")
    figure.savefig(pdf_path)
    figure.savefig(png_path, dpi=plots_dpi)
    plt.close(figure)
    logger.info("Persisted random-embeddings distribution plot to %s", png_path)

    return RandomEmbeddingsDistributionPlotResult(
        pdf_path=pdf_path,
        png_path=png_path,
        metric_labels=displayed_labels,
        per_metric_values=per_metric_values,
        reference_values=reference_values,
    )


def _collect_metric_values(
    *,
    per_iteration_metrics: list[dict[str, Any]],
    config: MetricBoxConfig,
) -> list[float]:
    values: list[float] = []
    for record in per_iteration_metrics:
        family_payload: dict[str, Any] | None = record.get(config.family)
        if family_payload is None:
            continue
        variant_payload: dict[str, Any] | None = family_payload.get(config.variant)
        if variant_payload is None:
            continue
        scalar_value: Any = variant_payload.get(config.scalar)
        if isinstance(scalar_value, (int, float)) and np.isfinite(scalar_value):
            values.append(float(scalar_value))
    return values


def _extract_reference_value(
    *,
    reference_metrics: dict[str, Any] | None,
    config: MetricBoxConfig,
) -> float | None:
    if reference_metrics is None:
        return None
    family_payload: dict[str, Any] | None = reference_metrics.get(config.family)
    if family_payload is None:
        return None
    variant_payload: dict[str, Any] | None = family_payload.get(config.variant)
    if variant_payload is None:
        return None
    scalar_value: Any = variant_payload.get(config.scalar)
    if isinstance(scalar_value, (int, float)) and np.isfinite(scalar_value):
        return float(scalar_value)
    return None
