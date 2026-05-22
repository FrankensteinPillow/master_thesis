"""Experiment definitions, plugged into the CLI via :mod:`.registry`."""

from experiments.base import (
    Experiment,
    ExperimentContext,
    ExperimentReport,
    TrainedPolicies,
    TwoPolicyExperimentTemplate,
)
from experiments.base_rl_experiment import BaseRLExperiment
from experiments.embedding_rl_experiment import TimeSeriesEmbeddingRLExperiment
from experiments.joint_autoencoder_rl_experiment import (
    JointAutoencoderRLExperiment,
)
from experiments.registry import EXPERIMENT_REGISTRY, resolve_experiment

__all__: list[str] = [
    "Experiment",
    "ExperimentContext",
    "ExperimentReport",
    "TrainedPolicies",
    "TwoPolicyExperimentTemplate",
    "BaseRLExperiment",
    "TimeSeriesEmbeddingRLExperiment",
    "JointAutoencoderRLExperiment",
    "EXPERIMENT_REGISTRY",
    "resolve_experiment",
]
