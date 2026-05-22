"""Joint autoencoder + RL experiment (two phases on ``BribeBanditWithHistoryEnv``).

Phase 1 trains a PPO policy on the history environment using the same
bag-of-tokens route features as ``base_rl``, while an LSTM-VAE is
trained *online* on the observations visited by the rollout collection
loop. A custom stable-baselines3 callback
(:class:`OnlineAutoencoderTrainingCallback`) owns the replay buffer and
performs β-VAE updates after every PPO rollout.

Phase 2 constructs a fresh PPO agent on the same history environment,
but plugs in the trained LSTM-VAE encoder as a custom features
extractor (see
:class:`AutoencoderEncoderFeaturesExtractor`). The encoder is frozen by
default so the policy network learns on top of a stable latent
representation — the hypothesis being that the lower-dimensional
temporally-aware embedding is a better state for the PPO policy than the
raw flattened ``K × (D + 1)`` observation.

Artifacts persisted by this experiment:

* ``phase_one_history_model.zip`` / ``phase_two_history_model.zip`` —
  the two trained PPO policies.
* ``joint_autoencoder.pt`` — LSTM-VAE state dict + dimensions.
* ``fig_mevx_two_phase_comparison.{pdf,png}`` — cumulative profit plot
  on the MEVx slice comparing Phase 1 vs Phase 2.
* ``fig_autoencoder_training.{pdf,png}`` — per-rollout AE losses.
* ``metrics.json`` — evaluation of both phases + baselines + AE report.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch

from agents.frozen_autoencoder_extractor import AutoencoderEncoderFeaturesExtractor
from agents.online_autoencoder_callback import OnlineAutoencoderTrainingCallback
from agents.ppo_agent import build_ppo_agent
from config import Settings
from data.splits import ExperimentData
from embeddings.online_autoencoder import (
    OnlineAutoencoderTrainingReport,
    resolve_torch_device,
)
from embeddings.vae_model import LSTMVariationalAutoencoder
from envs.history import BribeBanditWithHistoryEnv
from evaluation.baselines import (
    BaselineResult,
    evaluate_default_player,
)
from evaluation.history_eval import (
    HistoryEvaluationReport,
    evaluate_history_policy_mc,
)
from evaluation.joint_autoencoder_plots import (
    TwoPhaseComparisonResult,
    plot_autoencoder_training_losses,
    plot_two_phase_history_comparison,
)
from experiments.base import (
    Experiment,
    ExperimentContext,
    ExperimentReport,
    persist_run_inputs,
    persist_run_metrics,
)
from stable_baselines3 import PPO

logger: logging.Logger = logging.getLogger(__name__)

PHASE_ONE_MODEL_FILENAME: str = "phase_one_history_model.zip"
PHASE_TWO_MODEL_FILENAME: str = "phase_two_history_model.zip"
AUTOENCODER_FILENAME: str = "joint_autoencoder.pt"
TWO_PHASE_PLOT_BASENAME: str = "fig_mevx_two_phase_comparison"
AUTOENCODER_TRAINING_PLOT_BASENAME: str = "fig_autoencoder_training"


@dataclass(frozen=True)
class JointAutoencoderPolicies:
    """Bundle returned by the Phase 1 + Phase 2 training procedure."""

    phase_one_model: PPO
    phase_two_model: PPO
    history_test_env: BribeBanditWithHistoryEnv
    autoencoder: LSTMVariationalAutoencoder
    training_report: OnlineAutoencoderTrainingReport


class JointAutoencoderRLExperiment(Experiment):
    """Two-phase history-only experiment with an online-trained LSTM-VAE."""

    experiment_type: str = "joint_autoencoder_rl"

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)

    def run(self, context: ExperimentContext) -> ExperimentReport:
        logger.info("=== Experiment '%s' starting ===", context.run_name)

        persist_run_inputs(context)

        policies: JointAutoencoderPolicies = self._train_two_phases(context)
        self._persist_policy_artifacts(context=context, policies=policies)

        metrics: dict[str, Any] = self._evaluate_two_phases(
            context=context, policies=policies
        )

        plot_result: TwoPhaseComparisonResult = plot_two_phase_history_comparison(
            phase_one_model=policies.phase_one_model,
            phase_two_model=policies.phase_two_model,
            env_test=policies.history_test_env,
            test_arrays=context.data.test,
            evaluation=context.settings.evaluation,
            output_basename=context.artifacts_dir / TWO_PHASE_PLOT_BASENAME,
        )
        metrics["plot"] = plot_result.as_dict()

        training_plot_pdf, training_plot_png = plot_autoencoder_training_losses(
            training_report=policies.training_report,
            evaluation=context.settings.evaluation,
            output_basename=(
                context.artifacts_dir / AUTOENCODER_TRAINING_PLOT_BASENAME
            ),
        )
        metrics["autoencoder_training_report"] = policies.training_report.as_dict()
        metrics["autoencoder_training_plot"] = {
            "pdf_path": str(training_plot_pdf),
            "png_path": str(training_plot_png),
        }

        persist_run_metrics(context=context, metrics=metrics)

        logger.info("=== Experiment '%s' finished ===", context.run_name)
        return ExperimentReport(
            run_name=context.run_name,
            artifacts_dir=context.artifacts_dir,
            metrics=metrics,
        )

    def _train_two_phases(self, context: ExperimentContext) -> JointAutoencoderPolicies:
        data: ExperimentData = context.data
        env_settings = self.settings.env
        history_env_settings = self.settings.history_env
        joint_settings = self.settings.joint_autoencoder

        phase_one_train_env: BribeBanditWithHistoryEnv = self._build_history_env(
            data=data,
            seed=env_settings.train_seed,
            sample_mode=env_settings.sample_mode,
            use_train=True,
        )

        feature_dimension_per_step: int = phase_one_train_env.feature_dimension
        autoencoder_device: torch.device = resolve_torch_device(joint_settings.device)
        autoencoder: LSTMVariationalAutoencoder = LSTMVariationalAutoencoder(
            input_dimension=feature_dimension_per_step + 1,
            hidden_dimension=joint_settings.hidden_dim,
            latent_dimension=joint_settings.latent_dim,
        ).to(autoencoder_device)
        autoencoder_optimizer: torch.optim.Optimizer = torch.optim.Adam(
            autoencoder.parameters(), lr=joint_settings.learning_rate
        )
        joint_callback: OnlineAutoencoderTrainingCallback = (
            OnlineAutoencoderTrainingCallback(
                autoencoder=autoencoder,
                optimizer=autoencoder_optimizer,
                device=autoencoder_device,
                history_size=history_env_settings.history_model,
                feature_dimension_per_step=feature_dimension_per_step,
                settings=joint_settings,
            )
        )

        logger.info(
            "Phase 1: training history PPO + joint LSTM-VAE "
            "(hidden=%d, latent=%d, input_dim=%d, device=%s)",
            joint_settings.hidden_dim,
            joint_settings.latent_dim,
            feature_dimension_per_step + 1,
            autoencoder_device,
        )
        phase_one_model: PPO = build_ppo_agent(phase_one_train_env, self.settings.ppo)
        phase_one_model.learn(
            total_timesteps=self.settings.training.history_total_timesteps,
            callback=joint_callback,
        )

        logger.info(
            "Phase 2: training history PPO on frozen-AE latent (freeze_encoder=%s)",
            joint_settings.freeze_encoder_in_phase_two,
        )
        phase_two_train_env: BribeBanditWithHistoryEnv = self._build_history_env(
            data=data,
            seed=env_settings.train_seed,
            sample_mode=env_settings.sample_mode,
            use_train=True,
        )
        phase_two_policy_kwargs: dict[str, Any] = {
            "features_extractor_class": AutoencoderEncoderFeaturesExtractor,
            "features_extractor_kwargs": {
                "autoencoder": autoencoder,
                "history_size": history_env_settings.history_model,
                "feature_dimension_per_step": feature_dimension_per_step,
                "freeze_encoder": joint_settings.freeze_encoder_in_phase_two,
            },
        }
        phase_two_model: PPO = build_ppo_agent(
            phase_two_train_env,
            self.settings.ppo,
            policy_kwargs=phase_two_policy_kwargs,
        )
        phase_two_model.learn(
            total_timesteps=self.settings.training.history_total_timesteps
        )

        history_test_env: BribeBanditWithHistoryEnv = self._build_history_env(
            data=data,
            seed=env_settings.test_seed,
            sample_mode="sequential",
            use_train=False,
        )

        return JointAutoencoderPolicies(
            phase_one_model=phase_one_model,
            phase_two_model=phase_two_model,
            history_test_env=history_test_env,
            autoencoder=autoencoder,
            training_report=joint_callback.training_report,
        )

    def _evaluate_two_phases(
        self,
        context: ExperimentContext,
        policies: JointAutoencoderPolicies,
    ) -> dict[str, Any]:
        data: ExperimentData = context.data

        logger.info("Evaluating Phase 1 history policy (MC)")
        phase_one_report: HistoryEvaluationReport = evaluate_history_policy_mc(
            model=policies.phase_one_model,
            env_test=policies.history_test_env,
            test_arrays=data.test,
            df_test_index=data.df_test.index,
            df_full=data.df_full,
            evaluation=self.settings.evaluation,
        )

        logger.info("Evaluating Phase 2 history policy (MC)")
        phase_two_report: HistoryEvaluationReport = evaluate_history_policy_mc(
            model=policies.phase_two_model,
            env_test=policies.history_test_env,
            test_arrays=data.test,
            df_test_index=data.df_test.index,
            df_full=data.df_full,
            evaluation=self.settings.evaluation,
        )

        logger.info("Evaluating rule-based baselines")
        baseline_results: list[BaselineResult] = evaluate_default_player(
            env_test=policies.history_test_env,
            test_arrays=data.test,
            df_test_index=data.df_test.index,
            df_full=data.df_full,
            evaluation=self.settings.evaluation,
        )

        return {
            "phase_one_history_mc_eval": phase_one_report.as_dict(),
            "phase_two_history_mc_eval": phase_two_report.as_dict(),
            "baselines": [result.as_dict() for result in baseline_results],
        }

    def _persist_policy_artifacts(
        self,
        context: ExperimentContext,
        policies: JointAutoencoderPolicies,
    ) -> None:
        phase_one_path: Path = context.artifacts_dir / PHASE_ONE_MODEL_FILENAME
        phase_two_path: Path = context.artifacts_dir / PHASE_TWO_MODEL_FILENAME
        policies.phase_one_model.save(str(phase_one_path))
        policies.phase_two_model.save(str(phase_two_path))
        logger.info("Persisted Phase 1 history model to %s", phase_one_path)
        logger.info("Persisted Phase 2 history model to %s", phase_two_path)

        autoencoder_path: Path = context.artifacts_dir / AUTOENCODER_FILENAME
        torch.save(
            {
                "state_dict": policies.autoencoder.state_dict(),
                "input_dimension": policies.autoencoder.input_dimension,
                "hidden_dimension": policies.autoencoder.hidden_dimension,
                "latent_dimension": policies.autoencoder.latent_dimension,
            },
            autoencoder_path,
        )
        logger.info("Persisted trained autoencoder state to %s", autoencoder_path)

    def _build_history_env(
        self,
        *,
        data: ExperimentData,
        seed: int,
        sample_mode: Literal["sequential", "random"],
        use_train: bool,
    ) -> BribeBanditWithHistoryEnv:
        env_settings = self.settings.env
        history_env_settings = self.settings.history_env
        split = data.train if use_train else data.test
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
