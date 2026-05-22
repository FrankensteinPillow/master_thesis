"""History-conditioned single-step environment (``BribeBanditWithHistoryEnv``)."""

from __future__ import annotations

from typing import Any, Literal

import gymnasium as gym
import numpy as np
from gymnasium import spaces

SampleMode = Literal["sequential", "random"]
BribeStepResult = tuple[np.ndarray, float, bool, bool, dict[str, float]]
BribeResetResult = tuple[np.ndarray, dict[str, float]]


class BribeBanditWithHistoryEnv(gym.Env):
    """Bandit where the observation is the features + ``win_bribe`` for
    ``history_model`` randomly-chosen tics drawn from the last ``history_total``
    auctions, ordered chronologically and right-aligned.

    The reward is identical to :class:`BribeEnv` in logic: ``mev * (1 - bribe)``
    when the bribe exceeds ``true_bribes`` (the v2 threshold), otherwise 0,
    optionally shaped by a smooth edge-penalty.
    """

    metadata: dict[str, list[str]] = {"render_modes": []}

    def __init__(
        self,
        route_features: np.ndarray,
        win_bribes: np.ndarray,
        true_bribes: np.ndarray,
        mevs: np.ndarray,
        history_total: int = 10,
        history_model: int = 5,
        bribe_min: float = 0.001,
        bribe_max: float = 0.999,
        edge_tau: float = 0.0,
        miss_penalty_coefficient: float = 0.0,
        learnable_shift: bool = False,
        learnable_shift_max: float = 0.1,
        sample_mode: SampleMode = "sequential",
        seed: int | None = None,
    ) -> None:
        super().__init__()

        features: np.ndarray = np.asarray(route_features, dtype=np.float32)
        win_bribes_array: np.ndarray = np.asarray(win_bribes, dtype=np.float32)
        true_bribes_array: np.ndarray = np.asarray(true_bribes, dtype=np.float32)
        mevs_array: np.ndarray = np.asarray(mevs, dtype=np.float32)
        assert features.ndim == 2
        assert (
            win_bribes_array.shape[0]
            == features.shape[0]
            == true_bribes_array.shape[0]
            == mevs_array.shape[0]
        )

        self.features: np.ndarray = features
        self.win_bribes: np.ndarray = win_bribes_array
        self.true_bribes: np.ndarray = true_bribes_array
        self.mevs: np.ndarray = mevs_array
        self.number_of_examples: int = features.shape[0]
        self.feature_dimension: int = features.shape[1]
        self.history_total: int = int(history_total)
        self.history_model: int = int(history_model)
        assert 1 <= self.history_model <= self.history_total

        self.bribe_min: float = float(bribe_min)
        self.bribe_max: float = float(bribe_max)
        assert 0.0 < self.bribe_min < self.bribe_max < 1.0
        self.edge_tau: float = float(edge_tau)
        self.miss_penalty_coefficient: float = float(miss_penalty_coefficient)
        self.learnable_shift: bool = bool(learnable_shift)
        self.learnable_shift_max: float = float(learnable_shift_max)
        self.sample_mode: SampleMode = sample_mode
        self.random_generator: np.random.Generator = np.random.default_rng(seed)

        self.observation_dimension: int = self.history_model * (
            self.feature_dimension + 1
        )
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.observation_dimension,),
            dtype=np.float32,
        )
        if self.learnable_shift:
            self.action_space = spaces.Box(
                low=np.array([self.bribe_min, 0.0], dtype=np.float32),
                high=np.array(
                    [self.bribe_max, self.learnable_shift_max], dtype=np.float32
                ),
                dtype=np.float32,
            )
        else:
            self.action_space = spaces.Box(
                low=self.bribe_min, high=self.bribe_max, shape=(1,), dtype=np.float32
            )

        self.current_index: int = self.history_total
        self._order: np.ndarray = np.arange(self.number_of_examples, dtype=int)

    def _pick_history_indices(self, current_time: int) -> np.ndarray:
        window_start: int = max(0, current_time - self.history_total)
        window_length: int = current_time - window_start
        if window_length <= 0:
            return np.array([], dtype=int)

        number_to_sample: int = min(self.history_model, window_length)
        relative_indices: np.ndarray = self.random_generator.choice(
            window_length, size=number_to_sample, replace=False
        )
        relative_indices.sort()
        return window_start + relative_indices

    def build_observation(self, current_time: int) -> np.ndarray:
        """Construct the observation vector for the given time step.

        Exposed publicly because evaluators iterate through the test set and
        need to build observations deterministically per-index.
        """

        selected_indices: np.ndarray = self._pick_history_indices(current_time)
        number_selected: int = selected_indices.size

        feature_slab: np.ndarray = np.zeros(
            (self.history_model, self.feature_dimension), dtype=np.float32
        )
        win_bribe_slab: np.ndarray = np.zeros((self.history_model,), dtype=np.float32)
        if number_selected > 0:
            feature_slab[-number_selected:] = self.features[selected_indices]
            win_bribe_slab[-number_selected:] = self.win_bribes[selected_indices]

        return np.concatenate(
            [
                feature_slab.reshape(self.history_model * self.feature_dimension),
                win_bribe_slab,
            ],
            axis=0,
        )

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> BribeResetResult:
        if seed is not None:
            self.random_generator = np.random.default_rng(seed)
        if self.sample_mode == "random":
            self.current_index = int(
                self.random_generator.integers(low=0, high=self.number_of_examples)
            )
        else:
            self.current_index = (self.current_index + 1) % self.number_of_examples
        return self.build_observation(self.current_index), {}

    def action_to_bribe(self, action: np.ndarray) -> float:
        """Convert a raw policy action into the realised bribe fraction."""

        if self.learnable_shift:
            raw_bribe: float = float(action[0])
            shift: float = float(action[1])
            return float(np.clip(raw_bribe + shift, self.bribe_min, self.bribe_max))
        return float(np.clip(action[0], self.bribe_min, self.bribe_max))

    def step(self, action: np.ndarray) -> BribeStepResult:
        bribe: float = self.action_to_bribe(action)
        time_index: int = self.current_index
        true_bribe: float = float(self.true_bribes[time_index])
        mev: float = float(self.mevs[time_index])

        if bribe > true_bribe:
            base_profit: float = mev * (1.0 - bribe)
        elif self.miss_penalty_coefficient > 0.0:
            base_profit = -self.miss_penalty_coefficient * (true_bribe - bribe) * mev
        else:
            base_profit = 0.0
        reward: float = base_profit

        if self.edge_tau > 0.0:
            lower: float = self.bribe_min * 1.1
            upper: float = min(0.995, self.bribe_max * 0.99)
            low_violation: float = _smooth_relu(lower - bribe, tau=self.edge_tau)
            high_violation: float = _smooth_relu(bribe - upper, tau=self.edge_tau)
            reward -= (low_violation + high_violation) * max(mev, 1.0)

        if self.sample_mode == "random":
            self.current_index = int(
                self.random_generator.integers(low=0, high=self.number_of_examples)
            )
        else:
            self.current_index = (time_index + 1) % self.number_of_examples

        next_observation: np.ndarray = self.build_observation(self.current_index)
        info: dict[str, float] = {
            "t": float(time_index),
            "bribe": bribe,
            "true_bribe_v2": true_bribe,
            "mev": mev,
            "profit": base_profit,
        }
        return next_observation, float(reward), True, False, info


def _smooth_relu(z_value: float, tau: float) -> float:
    if tau <= 0.0:
        return 0.0
    return float(tau * np.log1p(np.exp(z_value / tau)))
