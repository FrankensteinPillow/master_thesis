"""Control experiment: RL on purely random per-route embeddings.

Hypothesis under test: does the content of the route embedding matter
for PPO at all, or does the agent extract most of its signal from the
*shape* of the observation (the per-route "fingerprint" effect)? This
experiment replaces the VAE-derived embedding with a fresh random
vector sampled per canonical route, inserts a learnable linear
projection ``W`` in front of the PPO policy (so the agent can still
linearly re-weight the random coordinates), and repeats the whole train
+ evaluate cycle for ``num_iterations`` independent seeds. The
resulting per-iteration metric distribution is compared against the
single-run :class:`TimeSeriesEmbeddingRLExperiment` score.

Artifacts produced:

* ``metrics.json`` — per-iteration results, aggregated mean/std/quantiles,
  and (optionally) the referenced ``embedding_rl`` metrics snapshot.
* ``random_embeddings_iterations.npz`` — per-iteration seeds plus the
  per-iteration (n_routes, latent_dim) random-embedding matrices and
  canonical route list. Preserved so the exact sample that produced any
  given iteration can be reproduced later.
* ``fig_random_embeddings_distribution.{pdf,png}`` — box-plot of the
  main metrics across the 50 iterations with a reference line from
  ``embedding_rl`` overlaid when available.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from stable_baselines3 import PPO

from agents.ppo_agent import build_ppo_agent
from agents.random_projection_extractor import (
    HistoryProjectionFeaturesExtractor,
    StatelessProjectionFeaturesExtractor,
)
from config import RandomEmbeddingsSettings, Settings
from data.pipeline import (
    FilteredAtlasFrames,
    build_filtered_atlas_frames,
)
from data.splits import ExperimentData, split_dataset
from embeddings.random_embeddings import (
    RandomEmbeddingStates,
    build_random_embedding_states,
)
from envs.history import BribeBanditWithHistoryEnv
from envs.stateless import BribeEnv
from evaluation.history_eval import (
    HistoryEvaluationReport,
    evaluate_history_policy_mc,
)
from evaluation.plots import MevxComparisonResult, plot_mevx_comparison
from evaluation.stateless_eval import (
    StatelessEvaluationReport,
    evaluate_stateless_policy,
)
from experiments.base import (
    Experiment,
    ExperimentContext,
    ExperimentReport,
    persist_run_inputs,
    persist_run_metrics,
)
from experiments.random_embeddings_plots import (
    RandomEmbeddingsDistributionPlotResult,
    plot_random_embeddings_distribution,
)

logger: logging.Logger = logging.getLogger(__name__)

ITERATIONS_ARTIFACT_FILENAME: str = "random_embeddings_iterations.npz"
DISTRIBUTION_PLOT_BASENAME: str = "fig_random_embeddings_distribution"
MEVX_PLOT_BASENAME_PER_ITERATION: str = "fig_mevx_comparison_iter"


@dataclass(frozen=True)
class IterationArtifacts:
    """Per-iteration raw output: models, envs, metrics, random embeddings."""

    iteration_index: int
    seed: int
    stateless_model: PPO
    history_model: PPO
    history_test_env: BribeBanditWithHistoryEnv
    iteration_data: ExperimentData
    random_embedding_states: RandomEmbeddingStates
    stateless_report: StatelessEvaluationReport
    history_report: HistoryEvaluationReport
    plot_result: MevxComparisonResult | None


class RandomEmbeddingsRLExperiment(Experiment):
    """Train-eval loop over random per-route embeddings + learnable projection.

    Inherits from :class:`Experiment` directly (not the two-policy
    template) because the standard template runs a single train/eval
    cycle; here we drive the outer iteration loop ourselves and then
    aggregate the metrics across iterations.
    """

    experiment_type: str = "random_embeddings_rl"

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self._filtered_frames: FilteredAtlasFrames | None = None

    def prepare_data(self) -> ExperimentData:
        """Produce a single ``ExperimentData`` for the CLI's context shell.

        The actual per-iteration ``ExperimentData`` values are built in
        :meth:`run` with fresh random embeddings each time; this method
        only needs to return a structurally valid dataset so the base
        :class:`~experiments.base.ExperimentContext` can be constructed.
        """

        self._filtered_frames = build_filtered_atlas_frames(self.settings.data)
        initial_rng: np.random.Generator = np.random.default_rng(
            self.settings.random_embeddings.base_random_seed
        )
        return self._build_experiment_data_with_random_embeddings(
            random_generator=initial_rng
        )

    def run(self, context: ExperimentContext) -> ExperimentReport:
        logger.info("=== Experiment '%s' starting ===", context.run_name)
        persist_run_inputs(context)

        random_embeddings_settings: RandomEmbeddingsSettings = (
            self.settings.random_embeddings
        )
        per_iteration_metrics: list[dict[str, Any]] = []
        per_iteration_embedding_matrices: list[np.ndarray] = []
        per_iteration_seeds: list[int] = []
        canonical_routes_of_first_iteration: list[str] | None = None

        for iteration_index in range(random_embeddings_settings.num_iterations):
            iteration_seed: int = (
                random_embeddings_settings.base_random_seed + iteration_index
            )
            logger.info(
                "--- Iteration %d/%d (seed=%d) ---",
                iteration_index + 1,
                random_embeddings_settings.num_iterations,
                iteration_seed,
            )
            iteration_random_generator: np.random.Generator = np.random.default_rng(
                iteration_seed
            )
            iteration_data: ExperimentData = (
                self._build_experiment_data_with_random_embeddings(
                    random_generator=iteration_random_generator
                )
            )
            # Rebuild the matrices a second time purely for archival — we need
            # the full (n_routes, latent_dim) tensor, which build_random keeps
            # in its RandomEmbeddingStates return value. Do so with an
            # independent generator of the same seed so the sample matches the
            # one that was actually used for training.
            archival_generator: np.random.Generator = np.random.default_rng(
                iteration_seed
            )
            archival_random_embeddings: RandomEmbeddingStates = (
                self._build_random_embeddings(random_generator=archival_generator)
            )

            iteration_artifacts: IterationArtifacts = (
                self._train_and_evaluate_iteration(
                    iteration_index=iteration_index,
                    iteration_seed=iteration_seed,
                    iteration_data=iteration_data,
                    random_embedding_states=archival_random_embeddings,
                    artifacts_dir=context.artifacts_dir,
                )
            )
            iteration_metrics_dict: dict[str, Any] = self._iteration_metrics_as_dict(
                iteration_artifacts
            )
            per_iteration_metrics.append(iteration_metrics_dict)

            canonical_routes: list[str] = sorted(
                archival_random_embeddings.embedding_by_canonical_route.keys()
            )
            if canonical_routes_of_first_iteration is None:
                canonical_routes_of_first_iteration = canonical_routes
            embedding_matrix: np.ndarray = np.stack(
                [
                    archival_random_embeddings.embedding_by_canonical_route[route]
                    for route in canonical_routes
                ]
            ).astype(np.float32)
            per_iteration_embedding_matrices.append(embedding_matrix)
            per_iteration_seeds.append(iteration_seed)

        aggregated_metrics: dict[str, dict[str, float]] = (
            aggregate_per_iteration_metrics(per_iteration_metrics)
        )
        reference_metrics: dict[str, Any] | None = self._load_reference_metrics()
        plot_result: RandomEmbeddingsDistributionPlotResult = (
            plot_random_embeddings_distribution(
                per_iteration_metrics=per_iteration_metrics,
                reference_metrics=reference_metrics,
                output_basename=context.artifacts_dir / DISTRIBUTION_PLOT_BASENAME,
                plots_dpi=self.settings.evaluation.plots_dpi,
            )
        )

        self._persist_per_iteration_embeddings(
            artifacts_dir=context.artifacts_dir,
            per_iteration_embedding_matrices=per_iteration_embedding_matrices,
            per_iteration_seeds=per_iteration_seeds,
            canonical_routes=canonical_routes_of_first_iteration or [],
        )

        metrics: dict[str, Any] = {
            "num_iterations": random_embeddings_settings.num_iterations,
            "stateless_total_timesteps": (
                random_embeddings_settings.stateless_total_timesteps
            ),
            "history_total_timesteps": (
                random_embeddings_settings.history_total_timesteps
            ),
            "latent_dim": random_embeddings_settings.latent_dim,
            "projected_dim": random_embeddings_settings.projected_dim,
            "per_iteration": per_iteration_metrics,
            "aggregated": aggregated_metrics,
            "plot": plot_result.as_dict(),
            "embedding_rl_reference": reference_metrics,
        }
        persist_run_metrics(context=context, metrics=metrics)

        logger.info("=== Experiment '%s' finished ===", context.run_name)
        return ExperimentReport(
            run_name=context.run_name,
            artifacts_dir=context.artifacts_dir,
            metrics=metrics,
        )

    def _build_experiment_data_with_random_embeddings(
        self, *, random_generator: np.random.Generator
    ) -> ExperimentData:
        if self._filtered_frames is None:
            self._filtered_frames = build_filtered_atlas_frames(self.settings.data)
        frames: FilteredAtlasFrames = self._filtered_frames
        random_embedding_states: RandomEmbeddingStates = self._build_random_embeddings(
            random_generator=random_generator, frames=frames
        )
        return split_dataset(
            df_full=frames.df_filtered,
            df_mev_eval=frames.df_mev_eval_aligned,
            states=random_embedding_states.states,
            test_size=self.settings.data.test_size,
            random_state=self.settings.data.random_state,
            shuffle=self.settings.data.shuffle_split,
        )

    def _build_random_embeddings(
        self,
        *,
        random_generator: np.random.Generator,
        frames: FilteredAtlasFrames | None = None,
    ) -> RandomEmbeddingStates:
        if frames is None:
            if self._filtered_frames is None:
                self._filtered_frames = build_filtered_atlas_frames(self.settings.data)
            frames = self._filtered_frames
        return build_random_embedding_states(
            dataframe=frames.df_filtered,
            latent_dim=self.settings.random_embeddings.latent_dim,
            rng=random_generator,
            distribution=self.settings.random_embeddings.distribution,
            min_abs_component_value=(
                self.settings.random_embeddings.min_abs_component_value
            ),
            max_resample_attempts=(
                self.settings.random_embeddings.max_resample_attempts
            ),
            canonicalize_unique_only=self.settings.embedding.canonicalize_unique_only,
        )

    def _train_and_evaluate_iteration(
        self,
        *,
        iteration_index: int,
        iteration_seed: int,
        iteration_data: ExperimentData,
        random_embedding_states: RandomEmbeddingStates,
        artifacts_dir: Path,
    ) -> IterationArtifacts:
        env_settings = self.settings.env
        random_embeddings_settings = self.settings.random_embeddings
        projected_dim: int = random_embeddings_settings.projected_dim

        stateless_train_env: BribeEnv = BribeEnv(
            states=iteration_data.train.states,
            true_bribes=iteration_data.train.win_bribe_v2,
            mevs=iteration_data.train.mevs,
            edge_tau=env_settings.edge_tau,
            miss_penalty_coefficient=env_settings.miss_penalty_coefficient,
            learnable_shift=env_settings.learnable_shift,
            learnable_shift_max=env_settings.learnable_shift_max,
        )
        stateless_policy_kwargs: dict[str, Any] = {
            "features_extractor_class": StatelessProjectionFeaturesExtractor,
            "features_extractor_kwargs": {"projected_dim": projected_dim},
        }
        stateless_model: PPO = build_ppo_agent(
            stateless_train_env,
            self.settings.ppo,
            policy_kwargs=stateless_policy_kwargs,
        )
        stateless_model.learn(
            total_timesteps=random_embeddings_settings.stateless_total_timesteps
        )

        history_train_env: BribeBanditWithHistoryEnv = self._build_history_env(
            iteration_data=iteration_data, use_train=True
        )
        history_policy_kwargs: dict[str, Any] = {
            "features_extractor_class": HistoryProjectionFeaturesExtractor,
            "features_extractor_kwargs": {
                "history_size": history_train_env.history_model,
                "feature_dimension_per_step": history_train_env.feature_dimension,
                "projected_dim": projected_dim,
            },
        }
        history_model: PPO = build_ppo_agent(
            history_train_env,
            self.settings.ppo,
            policy_kwargs=history_policy_kwargs,
        )
        history_model.learn(
            total_timesteps=random_embeddings_settings.history_total_timesteps
        )

        history_test_env: BribeBanditWithHistoryEnv = self._build_history_env(
            iteration_data=iteration_data, use_train=False
        )

        stateless_report: StatelessEvaluationReport = evaluate_stateless_policy(
            model=stateless_model,
            test_arrays=iteration_data.test,
            df_test_index=iteration_data.df_test.index,
            df_full=iteration_data.df_full,
            evaluation=self.settings.evaluation,
        )
        history_report: HistoryEvaluationReport = evaluate_history_policy_mc(
            model=history_model,
            env_test=history_test_env,
            test_arrays=iteration_data.test,
            df_test_index=iteration_data.df_test.index,
            df_full=iteration_data.df_full,
            evaluation=self.settings.evaluation,
        )

        plot_result: MevxComparisonResult | None = None
        if iteration_index == 0:
            plot_result = plot_mevx_comparison(
                stateless_model=stateless_model,
                history_model=history_model,
                env_test=history_test_env,
                test_arrays=iteration_data.test,
                evaluation=self.settings.evaluation,
                output_basename=(
                    artifacts_dir / f"{MEVX_PLOT_BASENAME_PER_ITERATION}_0"
                ),
            )

        return IterationArtifacts(
            iteration_index=iteration_index,
            seed=iteration_seed,
            stateless_model=stateless_model,
            history_model=history_model,
            history_test_env=history_test_env,
            iteration_data=iteration_data,
            random_embedding_states=random_embedding_states,
            stateless_report=stateless_report,
            history_report=history_report,
            plot_result=plot_result,
        )

    def _build_history_env(
        self, *, iteration_data: ExperimentData, use_train: bool
    ) -> BribeBanditWithHistoryEnv:
        env_settings = self.settings.env
        history_env_settings = self.settings.history_env
        split = iteration_data.train if use_train else iteration_data.test
        sample_mode = env_settings.sample_mode if use_train else "sequential"
        seed = env_settings.train_seed if use_train else env_settings.test_seed
        return BribeBanditWithHistoryEnv(
            route_features=split.states,
            win_bribes=split.win_bribe,
            true_bribes=split.win_bribe_v2,
            mevs=split.mevs,
            history_total=history_env_settings.history_total,
            history_model=history_env_settings.history_model,
            bribe_min=env_settings.bribe_min,
            bribe_max=env_settings.bribe_max,
            edge_tau=env_settings.edge_tau,
            miss_penalty_coefficient=env_settings.miss_penalty_coefficient,
            learnable_shift=env_settings.learnable_shift,
            learnable_shift_max=env_settings.learnable_shift_max,
            sample_mode=sample_mode,
            seed=seed,
        )

    def _iteration_metrics_as_dict(
        self, artifacts: IterationArtifacts
    ) -> dict[str, Any]:
        record: dict[str, Any] = {
            "iteration": artifacts.iteration_index,
            "seed": artifacts.seed,
            "stateless_eval": artifacts.stateless_report.as_dict(),
            "history_mc_eval": artifacts.history_report.as_dict(),
        }
        if artifacts.plot_result is not None:
            record["plot"] = artifacts.plot_result.as_dict()
        return record

    def _persist_per_iteration_embeddings(
        self,
        *,
        artifacts_dir: Path,
        per_iteration_embedding_matrices: list[np.ndarray],
        per_iteration_seeds: list[int],
        canonical_routes: list[str],
    ) -> None:
        if not per_iteration_embedding_matrices:
            return
        embedding_tensor: np.ndarray = np.stack(
            per_iteration_embedding_matrices, axis=0
        ).astype(np.float32)
        iterations_path: Path = artifacts_dir / ITERATIONS_ARTIFACT_FILENAME
        np.savez(
            iterations_path,
            embeddings=embedding_tensor,
            seeds=np.array(per_iteration_seeds, dtype=np.int64),
            canonical_routes=np.array(canonical_routes),
        )
        logger.info(
            "Persisted per-iteration random embeddings to %s (shape=%s)",
            iterations_path,
            embedding_tensor.shape,
        )

    def _load_reference_metrics(self) -> dict[str, Any] | None:
        """Load the referenced ``embedding_rl`` run's ``metrics.json`` if any."""

        reference_run_name: str | None = (
            self.settings.random_embeddings.reference_embedding_rl_run
        )
        if reference_run_name is None:
            return None
        reference_metrics_path: Path = (
            self.settings.artifacts.root_dir / reference_run_name / "metrics.json"
        )
        if not reference_metrics_path.exists():
            logger.warning(
                "Reference metrics not found at %s — skipping overlay",
                reference_metrics_path,
            )
            return None
        with reference_metrics_path.open("r", encoding="utf-8") as source:
            loaded: dict[str, Any] = json.load(source)
        logger.info(
            "Loaded reference embedding_rl metrics from %s", reference_metrics_path
        )
        return loaded


AGGREGATION_QUANTILES: list[float] = [0.25, 0.5, 0.75]


def aggregate_per_iteration_metrics(
    per_iteration_metrics: list[dict[str, Any]],
) -> dict[str, dict[str, float]]:
    """Collapse the per-iteration records into mean/std/quantile summaries.

    The keys we aggregate are the scalars the user cares about when
    comparing random embeddings against the single ``embedding_rl`` run:
    stateless v1/v2/mevx payoffs and profit-captured ratios, plus the
    history policy MC-mean profits and capture ratios.
    """

    flattened_values: dict[str, list[float]] = {}
    for record in per_iteration_metrics:
        for flat_key, flat_value in _flatten_scalar_metrics(record).items():
            flattened_values.setdefault(flat_key, []).append(flat_value)

    aggregated: dict[str, dict[str, float]] = {}
    for metric_name, values_list in flattened_values.items():
        values_array: np.ndarray = np.asarray(values_list, dtype=np.float64)
        finite_mask: np.ndarray = np.isfinite(values_array)
        finite_values: np.ndarray = values_array[finite_mask]
        if finite_values.size == 0:
            continue
        summary: dict[str, float] = {
            "count": float(finite_values.size),
            "mean": float(finite_values.mean()),
            "std": float(finite_values.std(ddof=1) if finite_values.size > 1 else 0.0),
            "min": float(finite_values.min()),
            "max": float(finite_values.max()),
        }
        for quantile_level in AGGREGATION_QUANTILES:
            summary[f"q{int(quantile_level * 100):02d}"] = float(
                np.quantile(finite_values, quantile_level)
            )
        aggregated[metric_name] = summary
    return aggregated


def _flatten_scalar_metrics(record: dict[str, Any]) -> dict[str, float]:
    """Produce a ``dotted.key → float`` mapping for one iteration record."""

    flat: dict[str, float] = {}
    stateless_eval: dict[str, dict[str, Any]] | None = record.get("stateless_eval")
    if stateless_eval is not None:
        for variant_key, variant_payload in stateless_eval.items():
            for scalar_key in ("custom_payoff_sum", "hit_rate", "profit_captured_pct"):
                value: Any = variant_payload.get(scalar_key)
                if isinstance(value, (int, float)):
                    flat[f"stateless.{variant_key}.{scalar_key}"] = float(value)
    history_eval: dict[str, dict[str, Any]] | None = record.get("history_mc_eval")
    if history_eval is not None:
        for variant_key, variant_payload in history_eval.items():
            for scalar_key in (
                "mean_profit",
                "std_profit",
                "mean_hit_rate",
                "profit_captured_pct",
            ):
                value = variant_payload.get(scalar_key)
                if isinstance(value, (int, float)):
                    flat[f"history.{variant_key}.{scalar_key}"] = float(value)
    return flat
