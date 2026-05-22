"""Global experiment configuration loaded via pydantic-settings.

Settings can be overridden via environment variables prefixed with ``MEV_`` or
via a ``.env`` file located in the project root.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]


class DataSettings(BaseSettings):
    """Where to find the raw dataset and how to pre-filter it."""

    model_config = SettingsConfigDict(env_prefix="MEV_DATA_", extra="ignore")

    file_path: Path = Field(default=PROJECT_ROOT / "atlas_mev.xlsx")
    sheet_name: str = "Atlas_top"
    target_delta: float = 0.01
    profit_upper_limit: float = 2000.0
    top_tail_frac: float = 1.0
    test_size: float = 0.5
    random_state: int = 42
    shuffle_split: bool = False


class EnvSettings(BaseSettings):
    """Parameters shared by both bandit-style environments."""

    model_config = SettingsConfigDict(env_prefix="MEV_ENV_", extra="ignore")

    bribe_min: float = 0.001
    bribe_max: float = 0.999
    edge_tau: float = 0.002
    miss_penalty_coefficient: float = 0.0
    learnable_shift: bool = False
    learnable_shift_max: float = 0.1
    sample_mode: Literal["sequential", "random"] = "sequential"
    train_seed: int = 42
    test_seed: int = 123


class HistoryEnvSettings(BaseSettings):
    """Extra parameters for the history-conditioned environment."""

    model_config = SettingsConfigDict(env_prefix="MEV_HIST_", extra="ignore")

    history_total: int = 10
    history_model: int = 5
    use_lstm_features_extractor: bool = False
    lstm_features_extractor_hidden: int = 32


class PPOSettings(BaseSettings):
    """PPO hyperparameters passed directly to stable-baselines3."""

    model_config = SettingsConfigDict(env_prefix="MEV_PPO_", extra="ignore")

    learning_rate: float = 1e-5
    n_steps: int = 128
    batch_size: int = 128
    ent_coef: float = 0.01
    gae_lambda: float = 0.95
    gamma: float = 0.99
    clip_range: float = 0.2
    n_epochs: int = 7
    verbose: int = 0
    device: Literal["cpu", "cuda", "auto"] = "cpu"
    seed: int = 42


class TrainingSettings(BaseSettings):
    """Total timesteps per experiment."""

    model_config = SettingsConfigDict(env_prefix="MEV_TRAIN_", extra="ignore")

    stateless_total_timesteps: int = 200_000
    history_total_timesteps: int = 500_000


class EvaluationSettings(BaseSettings):
    """Parameters for evaluation (single-shot and Monte-Carlo)."""

    model_config = SettingsConfigDict(env_prefix="MEV_EVAL_", extra="ignore")

    post_shift: float = 0.03
    post_cap: float = 0.98
    hit_cap: float = 0.99
    mc_n_runs: int = 100
    mc_hist_seed_base: int = 123
    mc_sample_actions: bool = False
    plots_dpi: int = 300


class EmbeddingSettings(BaseSettings):
    """Configuration for the LSTM-VAE time-series route embeddings.

    Controls the per-ROUTE feature engineering window, the LSTM-VAE
    architecture, and the optimizer schedule used to fit it.
    """

    model_config = SettingsConfigDict(env_prefix="MEV_EMB_", extra="ignore")

    base_columns: list[str] = ["PROFIT", "MEV", "WIN_BID", "WIN_BRIBE", "BIDS_COUNT"]
    lags: list[int] = [1, 3, 5]
    roll_short_window: int = 5
    roll_long_window: int = 10
    ema_span: int = 5
    canonicalize_unique_only: bool = True
    max_sequence_length: int | None = 200

    hidden_dim: int = 64
    latent_dim: int = 16
    epochs: int = 130
    batch_size: int = 4
    learning_rate: float = 1e-3
    train_route_test_size: float = 0.5
    train_route_random_state: int = 42
    device: Literal["cpu", "cuda", "auto"] = "auto"

    beta_warmup_epochs: int = 30
    beta_max: float = 1.0

    train_only_routes: bool = True
    concat_with_bag_of_tokens: bool = False


class RandomEmbeddingsSettings(BaseSettings):
    """Configuration for the random-embeddings control experiment.

    This experiment treats the per-route embedding as a pure random draw
    instead of a learned representation. Each iteration samples a fresh
    set of non-zero random vectors (one per canonical route) and trains a
    short stateless + history PPO pair on top of them. A learnable
    projection layer ``W`` is inserted at the start of every policy so
    the agent can linearly re-weight the random coordinates. Over many
    iterations the aggregated metric distribution tells us how much
    signal the learned embedding in ``embedding_rl`` actually carries.
    """

    model_config = SettingsConfigDict(env_prefix="MEV_RANDOM_EMB_", extra="ignore")

    latent_dim: int = 16
    projected_dim: int = 16
    num_iterations: int = 50
    stateless_total_timesteps: int = 1_000
    history_total_timesteps: int = 1_000
    base_random_seed: int = 1_000
    distribution: Literal["normal", "uniform"] = "normal"
    min_abs_component_value: float = 1e-3
    max_resample_attempts: int = 64
    reference_embedding_rl_run: str | None = None


class NGramRouteSettings(BaseSettings):
    """Configuration for the bigram/trigram route feature experiment.

    This experiment keeps the ``base_rl`` training flow but enriches the
    per-row ROUTE feature vector with counts of n-grams beyond unigrams.
    ``extra_ngram_sizes`` controls which n-gram sizes are appended to the
    baseline bag-of-tokens features (defaults to bigrams + trigrams).
    """

    model_config = SettingsConfigDict(env_prefix="MEV_NGRAM_ROUTE_", extra="ignore")

    extra_ngram_sizes: list[int] = [2, 3]


class JointAutoencoderSettings(BaseSettings):
    """Configuration for the joint autoencoder experiment.

    Controls the autoencoder trained *online* alongside the Phase 1 PPO
    policy (on history-env observations), the replay buffer retaining
    observations across PPO rollouts, and the Phase 2 encoder wiring
    (frozen vs. fine-tuned custom features extractor over the frozen
    latent).
    """

    model_config = SettingsConfigDict(env_prefix="MEV_JOINT_AE_", extra="ignore")

    hidden_dim: int = 64
    latent_dim: int = 16
    learning_rate: float = 1e-3
    replay_buffer_size: int = 10_000
    minibatch_size: int = 64
    updates_per_rollout: int = 10
    beta_warmup_rollouts: int = 50
    beta_max: float = 1.0
    freeze_encoder_in_phase_two: bool = True
    log_every_n_rollouts: int = 10
    device: Literal["cpu", "cuda", "auto"] = "auto"


class ArtifactSettings(BaseSettings):
    """Where artifacts (metrics, logs, models, figures) are persisted."""

    model_config = SettingsConfigDict(env_prefix="MEV_ART_", extra="ignore")

    root_dir: Path = PROJECT_ROOT / "artifacts"


class Settings(BaseSettings):
    """Top-level settings composing every sub-section."""

    model_config = SettingsConfigDict(
        env_prefix="MEV_",
        env_nested_delimiter="__",
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    data: DataSettings = Field(default_factory=DataSettings)
    env: EnvSettings = Field(default_factory=EnvSettings)
    history_env: HistoryEnvSettings = Field(default_factory=HistoryEnvSettings)
    ppo: PPOSettings = Field(default_factory=PPOSettings)
    training: TrainingSettings = Field(default_factory=TrainingSettings)
    evaluation: EvaluationSettings = Field(default_factory=EvaluationSettings)
    embedding: EmbeddingSettings = Field(default_factory=EmbeddingSettings)
    random_embeddings: RandomEmbeddingsSettings = Field(
        default_factory=RandomEmbeddingsSettings
    )
    ngram_route: NGramRouteSettings = Field(default_factory=NGramRouteSettings)
    joint_autoencoder: JointAutoencoderSettings = Field(
        default_factory=JointAutoencoderSettings
    )
    artifacts: ArtifactSettings = Field(default_factory=ArtifactSettings)


def build_settings() -> Settings:
    """Load settings from environment variables and the optional ``.env`` file."""

    return Settings()
