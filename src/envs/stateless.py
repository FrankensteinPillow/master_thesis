"""Single-step bandit-style environment without history (``BribeEnv``)."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

BribeStepResult = tuple[np.ndarray, float, bool, bool, dict[str, float]]
BribeResetResult = tuple[np.ndarray, dict[str, float]]


class BribeEnv(gym.Env):
    """One-step bribe-selection bandit.

    Observation: a feature vector describing the auction route.
    Action: a continuous bribe fraction in ``[0, 1]``. When
    ``learnable_shift`` is enabled, the action is 2-dimensional
    ``(raw_bribe, shift)`` and the realised bribe is
    ``clip(raw_bribe + shift, 0, 1)`` — the policy then learns the right
    shift instead of relying on the heuristic ``post_shift`` applied by the
    evaluator.
    Reward: ``mev * (1 - bribe)`` if ``bribe > true_bribe`` else either ``0``
    or, when ``miss_penalty_coefficient > 0``, a smooth negative signal
    ``-miss_penalty_coefficient * (true_bribe - bribe) * mev`` that gives
    the agent a gradient even on misses. The edge-penalty discourages bids
    near the ``[0, 1]`` boundaries.
    """

    metadata: dict[str, list[str]] = {"render_modes": []}

    def __init__(
        self,
        states: np.ndarray,
        true_bribes: np.ndarray,
        mevs: np.ndarray,
        edge_lower_bound: float = 0.03,
        edge_upper_bound: float = 0.95,
        edge_tau: float = 0.002,
        edge_coefficient: float = 0.7,
        miss_penalty_coefficient: float = 0.0,
        learnable_shift: bool = False,
        learnable_shift_max: float = 0.1,
    ) -> None:
        super().__init__()
        self.states: np.ndarray = states.astype(np.float32)
        self.true_bribes: np.ndarray = true_bribes.astype(np.float32)
        self.mevs: np.ndarray = mevs.astype(np.float32)
        self.number_of_examples: int = len(self.states)

        self.observation_space = spaces.Box(
            low=0.0,
            high=np.inf,
            shape=(self.states.shape[1],),
            dtype=np.float32,
        )
        self.learnable_shift: bool = bool(learnable_shift)
        self.learnable_shift_max: float = float(learnable_shift_max)
        if self.learnable_shift:
            self.action_space = spaces.Box(
                low=np.array([0.0, 0.0], dtype=np.float32),
                high=np.array([1.0, self.learnable_shift_max], dtype=np.float32),
                dtype=np.float32,
            )
        else:
            self.action_space = spaces.Box(
                low=0.0, high=1.0, shape=(1,), dtype=np.float32
            )

        self.edge_lower_bound: float = edge_lower_bound
        self.edge_upper_bound: float = edge_upper_bound
        self.edge_tau: float = edge_tau
        self.edge_coefficient: float = edge_coefficient
        self.miss_penalty_coefficient: float = float(miss_penalty_coefficient)

        self.random_generator: np.random.Generator = np.random.default_rng()
        self.current_index: int = -1

    def action_to_bribe(self, action: np.ndarray) -> float:
        """Convert a raw policy action into the realised bribe fraction.

        Centralises the action interpretation so evaluators don't duplicate
        the ``learnable_shift`` branching logic.
        """

        if self.learnable_shift:
            raw_bribe: float = float(action[0])
            shift: float = float(action[1])
            return float(np.clip(raw_bribe + shift, 0.0, 1.0))
        return float(np.clip(action[0], 0.0, 1.0))

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> BribeResetResult:
        if seed is not None:
            self.random_generator = np.random.default_rng(seed)
        self.current_index = (self.current_index + 1) % self.number_of_examples
        return self.states[self.current_index], {}

    def step(self, action: np.ndarray) -> BribeStepResult:
        bribe: float = self.action_to_bribe(action)
        true_bribe: float = float(self.true_bribes[self.current_index])
        mev: float = float(self.mevs[self.current_index])

        if bribe > true_bribe:
            base_profit: float = mev * (1.0 - bribe)
        elif self.miss_penalty_coefficient > 0.0:
            base_profit = -self.miss_penalty_coefficient * (true_bribe - bribe) * mev
        else:
            base_profit = 0.0
        edge_penalty: float = self._edge_penalty(bribe=bribe, mev=mev)
        reward: float = base_profit - edge_penalty

        next_index: int = (self.current_index + 1) % self.number_of_examples
        next_observation: np.ndarray = self.states[next_index]
        self.current_index = next_index

        info: dict[str, float] = {
            "bribe": bribe,
            "true_bribe": true_bribe,
            "mev": mev,
            "profit": base_profit,
        }
        return next_observation, float(reward), True, False, info

    def _edge_penalty(self, *, bribe: float, mev: float) -> float:
        lower: float = self.edge_lower_bound
        upper: float = self.edge_upper_bound
        tau: float = self.edge_tau
        scale: float = max(1.0, mev)

        smooth_lower_violation: float = _smooth_relu(lower - bribe, tau=tau)
        smooth_upper_violation: float = _smooth_relu(bribe - upper, tau=tau)

        normalised_lower: float = smooth_lower_violation / max(lower, 1e-6)
        normalised_upper: float = smooth_upper_violation / max(1.0 - upper, 1e-6)
        return (
            self.edge_coefficient * scale * (normalised_lower**2 + normalised_upper**2)
        )


def _smooth_relu(z_value: float, tau: float) -> float:
    """``tau * log(1 + exp(z/tau))`` — a numerically stable softplus."""

    if tau <= 0.0:
        return 0.0
    return float(tau * np.log1p(np.exp(z_value / tau)))
