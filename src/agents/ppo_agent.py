"""PPO agent factory parameterised by :class:`~config.PPOSettings`.

Device selection:

* ``cpu`` (default) — the notebook's chosen device; best for small MLP
  policies because kernel-launch overhead on GPU dominates for batch sizes
  in the low hundreds (stable-baselines3 itself prints a warning when GPU
  is used with ``MlpPolicy``).
* ``cuda`` — explicitly opt-in to GPU if the user wants it.
* ``auto`` — let stable-baselines3 pick.
"""

from __future__ import annotations

import logging
from typing import Any

import gymnasium as gym
from stable_baselines3 import PPO

from config import PPOSettings

logger: logging.Logger = logging.getLogger(__name__)


def build_ppo_agent(
    environment: gym.Env,
    settings: PPOSettings,
    *,
    policy_kwargs: dict[str, Any] | None = None,
) -> PPO:
    """Build a PPO agent from the shared settings block.

    ``policy_kwargs`` is forwarded verbatim to ``stable_baselines3.PPO`` so
    callers can plug in a custom features extractor (e.g. the LSTM extractor
    used by the embedding-based history experiment).
    """

    logger.info(
        "Building PPO agent: lr=%s, n_steps=%d, batch_size=%d, device=%s, "
        "custom_policy_kwargs=%s",
        settings.learning_rate,
        settings.n_steps,
        settings.batch_size,
        settings.device,
        policy_kwargs is not None,
    )
    return PPO(
        "MlpPolicy",
        environment,
        learning_rate=settings.learning_rate,
        n_steps=settings.n_steps,
        batch_size=settings.batch_size,
        ent_coef=settings.ent_coef,
        gae_lambda=settings.gae_lambda,
        gamma=settings.gamma,
        clip_range=settings.clip_range,
        n_epochs=settings.n_epochs,
        verbose=settings.verbose,
        device=settings.device,
        seed=settings.seed,
        policy_kwargs=policy_kwargs,
    )
