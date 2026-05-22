"""Baseline RL experiment: обучает stateless и history политики и считает метрики.

Это отправной эксперимент проекта. Все последующие эксперименты будут
построены по тому же принципу — обучение на обоих окружениях
(``BribeEnv`` и ``BribeBanditWithHistoryEnv``), оценка обеих политик и
построение сравнительного графика в конце.
"""

from __future__ import annotations

import logging
from typing import Any

from stable_baselines3 import PPO

from agents.ppo_agent import build_ppo_agent
from config import Settings
from envs.history import BribeBanditWithHistoryEnv
from envs.stateless import BribeEnv
from evaluation.baselines import (
    BaselineResult,
    evaluate_default_player,
)
from evaluation.history_eval import (
    HistoryEvaluationReport,
    evaluate_history_policy_mc,
)
from evaluation.stateless_eval import (
    StatelessEvaluationReport,
    evaluate_stateless_policy,
)
from experiments.base import (
    ExperimentContext,
    TrainedPolicies,
    TwoPolicyExperimentTemplate,
)

logger: logging.Logger = logging.getLogger(__name__)


class BaseRLExperiment(TwoPolicyExperimentTemplate):
    """Отправной RL-эксперимент: обучение PPO на обоих окружениях."""

    experiment_type: str = "base_rl"

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)

    def history_policy_kwargs(
        self, history_train_env: BribeBanditWithHistoryEnv
    ) -> dict[str, Any] | None:
        """Hook letting subclasses inject custom features extractors etc.

        Default ``base_rl`` returns ``None`` (vanilla MLP policy). The
        embedding experiment overrides this to plug in
        :class:`HistoryLSTMFeaturesExtractor` when configured.
        """

        del history_train_env
        return None

    def train(self, context: ExperimentContext) -> TrainedPolicies:
        data = context.data
        env_settings = self.settings.env

        logger.info("Training stateless policy")
        stateless_env = BribeEnv(
            states=data.train.states,
            true_bribes=data.train.win_bribe_v2,
            mevs=data.train.mevs,
            edge_tau=env_settings.edge_tau,
            miss_penalty_coefficient=env_settings.miss_penalty_coefficient,
            learnable_shift=env_settings.learnable_shift,
            learnable_shift_max=env_settings.learnable_shift_max,
        )
        stateless_model: PPO = build_ppo_agent(stateless_env, self.settings.ppo)
        stateless_model.learn(
            total_timesteps=self.settings.training.stateless_total_timesteps
        )

        logger.info("Training history-conditioned policy")
        history_train_env = BribeBanditWithHistoryEnv(
            route_features=data.train.states,
            win_bribes=data.train.win_bribe,
            true_bribes=data.train.win_bribe_v2,
            mevs=data.train.mevs,
            history_total=self.settings.history_env.history_total,
            history_model=self.settings.history_env.history_model,
            bribe_min=env_settings.bribe_min,
            bribe_max=env_settings.bribe_max,
            edge_tau=env_settings.edge_tau,
            miss_penalty_coefficient=env_settings.miss_penalty_coefficient,
            learnable_shift=env_settings.learnable_shift,
            learnable_shift_max=env_settings.learnable_shift_max,
            sample_mode=env_settings.sample_mode,
            seed=env_settings.train_seed,
        )
        history_model: PPO = build_ppo_agent(
            history_train_env,
            self.settings.ppo,
            policy_kwargs=self.history_policy_kwargs(history_train_env),
        )
        history_model.learn(
            total_timesteps=self.settings.training.history_total_timesteps
        )

        history_test_env = BribeBanditWithHistoryEnv(
            route_features=data.test.states,
            win_bribes=data.test.win_bribe,
            true_bribes=data.test.win_bribe_v2,
            mevs=data.test.mevs,
            history_total=self.settings.history_env.history_total,
            history_model=self.settings.history_env.history_model,
            bribe_min=env_settings.bribe_min,
            bribe_max=env_settings.bribe_max,
            edge_tau=env_settings.edge_tau,
            miss_penalty_coefficient=env_settings.miss_penalty_coefficient,
            learnable_shift=env_settings.learnable_shift,
            learnable_shift_max=env_settings.learnable_shift_max,
            sample_mode="sequential",
            seed=env_settings.test_seed,
        )

        return TrainedPolicies(
            stateless_model=stateless_model,
            history_model=history_model,
            history_test_env=history_test_env,
        )

    def evaluate(
        self, context: ExperimentContext, policies: TrainedPolicies
    ) -> dict[str, Any]:
        data = context.data

        stateless_report: StatelessEvaluationReport = evaluate_stateless_policy(
            model=policies.stateless_model,
            test_arrays=data.test,
            df_test_index=data.df_test.index,
            df_full=data.df_full,
            evaluation=self.settings.evaluation,
        )

        history_report: HistoryEvaluationReport = evaluate_history_policy_mc(
            model=policies.history_model,
            env_test=policies.history_test_env,
            test_arrays=data.test,
            df_test_index=data.df_test.index,
            df_full=data.df_full,
            evaluation=self.settings.evaluation,
        )

        baseline_results: list[BaselineResult] = evaluate_default_player(
            env_test=policies.history_test_env,
            test_arrays=data.test,
            df_test_index=data.df_test.index,
            df_full=data.df_full,
            evaluation=self.settings.evaluation,
        )

        return {
            "stateless_eval": stateless_report.as_dict(),
            "history_mc_eval": history_report.as_dict(),
            "baselines": [result.as_dict() for result in baseline_results],
        }
