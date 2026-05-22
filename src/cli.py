"""Typer CLI: installed as ``mev-rl`` (see ``pyproject.toml``)."""

from __future__ import annotations

import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Annotated

import typer

from config import Settings, build_settings
from experiments.base import (
    Experiment,
    ExperimentContext,
    ExperimentReport,
)
from experiments.registry import (
    EXPERIMENT_REGISTRY,
    resolve_experiment,
)
from logging_setup import configure_logging, get_logger

app: typer.Typer = typer.Typer(
    help="Reinforcement learning experiments for web-3 auction bribe bidding.",
    add_completion=False,
    no_args_is_help=True,
)

RUN_TIMESTAMP_FORMAT: str = "%Y%m%d-%H%M%S"


@app.command()
def run(
    experiment_type: Annotated[
        str,
        typer.Option(
            "--experiment",
            "-e",
            help=f"Experiment type. One of: {', '.join(sorted(EXPERIMENT_REGISTRY))}.",
        ),
    ],
    run_tag: Annotated[
        str | None,
        typer.Option(
            "--tag",
            "-t",
            help="Optional suffix appended to the artifacts directory name.",
        ),
    ] = None,
    artifacts_root: Annotated[
        Path | None,
        typer.Option(
            "--artifacts-root",
            help="Override the artifacts root directory (defaults to config).",
        ),
    ] = None,
) -> None:
    """Run a single experiment and persist artifacts (logs, metrics, model)."""

    settings: Settings = build_settings()
    if artifacts_root is not None:
        settings.artifacts.root_dir = artifacts_root

    run_name: str = _compose_run_name(experiment_type=experiment_type, run_tag=run_tag)
    artifacts_dir: Path = settings.artifacts.root_dir / run_name
    configure_logging(artifacts_dir=artifacts_dir)

    logger: logging.Logger = get_logger(__name__)
    logger.info("Artifacts directory: %s", artifacts_dir)
    logger.info("Available experiments: %s", ", ".join(sorted(EXPERIMENT_REGISTRY)))
    logger.info("Selected experiment: %s", experiment_type)

    experiment_class = resolve_experiment(experiment_type)
    experiment: Experiment = experiment_class(settings)

    logger.info("Preparing data")
    data = experiment.prepare_data()

    context = ExperimentContext(
        run_name=run_name,
        artifacts_dir=artifacts_dir,
        settings=settings,
        data=data,
    )

    try:
        report: ExperimentReport = experiment.run(context)
    except Exception:
        logger.exception("Experiment '%s' failed", run_name)
        raise typer.Exit(code=1)

    logger.info("Report summary: %s", report.run_name)
    logger.info("Artifacts stored under: %s", report.artifacts_dir)


@app.command(name="list")
def list_experiments() -> None:
    """Print the available experiment types."""

    for experiment_name in sorted(EXPERIMENT_REGISTRY):
        typer.echo(experiment_name)


def _compose_run_name(*, experiment_type: str, run_tag: str | None) -> str:
    timestamp: str = datetime.now().strftime(RUN_TIMESTAMP_FORMAT)
    if run_tag:
        return f"{experiment_type}__{timestamp}__{run_tag}"
    return f"{experiment_type}__{timestamp}"


def main() -> None:
    app()


if __name__ == "__main__":
    sys.exit(app())
