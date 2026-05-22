"""Abstract experiment + two-policy template used by ``base_rl`` and ``embedding_rl``.

The base :class:`Experiment` only requires each concrete subclass to
implement ``run`` — anything the CLI invokes. Experiments that share the
common "train a stateless policy + train a history policy + plot them
against the realized MEVx slice" template inherit from
:class:`TwoPolicyExperimentTemplate` instead, which wires that flow in
terms of abstract ``train`` / ``evaluate`` hooks. Experiments with a
different structure (e.g. the two-phase autoencoder experiment) extend
:class:`Experiment` directly and drive their own orchestration while
still reusing :func:`persist_run_inputs` / :func:`persist_run_metrics`
for the shared artifact format.
"""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from stable_baselines3 import PPO

from config import Settings
from data.pipeline import prepare_experiment_data
from data.splits import ExperimentData
from envs.history import BribeBanditWithHistoryEnv
from evaluation.plots import MevxComparisonResult, plot_mevx_comparison


@dataclass(frozen=True)
class ExperimentContext:
    """Per-run context shared across experiment methods."""

    run_name: str
    artifacts_dir: Path
    settings: Settings
    data: ExperimentData


@dataclass(frozen=True)
class TrainedPolicies:
    """Обе обученные RL-политики плюс тестовое history-окружение для оценки."""

    stateless_model: PPO
    history_model: PPO
    history_test_env: BribeBanditWithHistoryEnv


@dataclass(frozen=True)
class ExperimentReport:
    """What ``Experiment.run`` returns for the CLI to persist and log."""

    run_name: str
    artifacts_dir: Path
    metrics: dict[str, Any]


logger: logging.Logger = logging.getLogger(__name__)

STATELESS_MODEL_FILENAME: str = "stateless_model.zip"
HISTORY_MODEL_FILENAME: str = "history_model.zip"
COMPARISON_PLOT_BASENAME: str = "fig_mevx_comparison"


class Experiment(ABC):
    """Root abstraction: accepts a :class:`Settings` and emits an :class:`ExperimentReport`."""

    experiment_type: str

    def __init__(self, settings: Settings) -> None:
        self.settings: Settings = settings

    def prepare_data(self) -> ExperimentData:
        return prepare_experiment_data(self.settings.data)

    @abstractmethod
    def run(self, context: ExperimentContext) -> ExperimentReport:
        """Execute the experiment end-to-end and return the produced artifacts."""


class TwoPolicyExperimentTemplate(Experiment, ABC):
    """Shared template for experiments that train a stateless + history pair.

    Concrete subclasses supply ``train`` and ``evaluate`` hooks; the
    template handles artifact persistence, cumulative-profit plotting and
    metrics serialisation. This is the flow behind ``base_rl`` and
    ``embedding_rl`` — experiments that deviate from it (e.g. the joint
    autoencoder experiment, which trains two history policies in two
    phases) extend :class:`Experiment` directly.
    """

    @abstractmethod
    def train(self, context: ExperimentContext) -> TrainedPolicies:
        """Обучить обе политики (stateless и history) и вернуть их вместе с test env."""

    @abstractmethod
    def evaluate(
        self, context: ExperimentContext, policies: TrainedPolicies
    ) -> dict[str, Any]:
        """Посчитать метрики по обученным политикам для JSON-сериализации."""

    def run(self, context: ExperimentContext) -> ExperimentReport:
        logger.info("=== Experiment '%s' starting ===", context.run_name)

        persist_run_inputs(context)

        policies: TrainedPolicies = self.train(context)
        _persist_two_policies(context=context, policies=policies)

        metrics: dict[str, Any] = self.evaluate(context, policies)

        plot_result: MevxComparisonResult = _render_comparison_plot(
            context=context, policies=policies
        )
        metrics["plot"] = plot_result.as_dict()

        persist_run_metrics(context=context, metrics=metrics)

        logger.info("=== Experiment '%s' finished ===", context.run_name)
        return ExperimentReport(
            run_name=context.run_name,
            artifacts_dir=context.artifacts_dir,
            metrics=metrics,
        )


def persist_run_inputs(context: ExperimentContext) -> None:
    """Write the resolved :class:`Settings` snapshot to ``inputs.json``."""

    inputs_path: Path = context.artifacts_dir / "inputs.json"
    dumped: dict[str, Any] = json.loads(context.settings.model_dump_json())
    dumped["run_name"] = context.run_name
    dumped["experiment_type"] = context.run_name.split("__")[0]
    with inputs_path.open("w", encoding="utf-8") as sink:
        json.dump(dumped, sink, indent=2, default=str)
    logger.info("Persisted run inputs to %s", inputs_path)


def persist_run_metrics(context: ExperimentContext, metrics: dict[str, Any]) -> None:
    """Write the experiment's metrics dictionary to ``metrics.json``."""

    metrics_path: Path = context.artifacts_dir / "metrics.json"
    with metrics_path.open("w", encoding="utf-8") as sink:
        json.dump(metrics, sink, indent=2, default=str)
    logger.info("Persisted metrics to %s", metrics_path)


def _persist_two_policies(
    context: ExperimentContext, policies: TrainedPolicies
) -> None:
    stateless_path: Path = context.artifacts_dir / STATELESS_MODEL_FILENAME
    history_path: Path = context.artifacts_dir / HISTORY_MODEL_FILENAME
    policies.stateless_model.save(str(stateless_path))
    policies.history_model.save(str(history_path))
    logger.info("Persisted stateless model to %s", stateless_path)
    logger.info("Persisted history model to %s", history_path)


def _render_comparison_plot(
    context: ExperimentContext, policies: TrainedPolicies
) -> MevxComparisonResult:
    plot_basename: Path = context.artifacts_dir / COMPARISON_PLOT_BASENAME
    return plot_mevx_comparison(
        stateless_model=policies.stateless_model,
        history_model=policies.history_model,
        env_test=policies.history_test_env,
        test_arrays=context.data.test,
        evaluation=context.settings.evaluation,
        output_basename=plot_basename,
    )
