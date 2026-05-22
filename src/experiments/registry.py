"""Mapping from CLI experiment names to concrete :class:`Experiment` classes."""

from __future__ import annotations

from experiments.base import Experiment
from experiments.base_rl_experiment import BaseRLExperiment
from experiments.embedding_rl_experiment import TimeSeriesEmbeddingRLExperiment
from experiments.joint_autoencoder_rl_experiment import JointAutoencoderRLExperiment
from experiments.ngram_route_rl_experiment import NGramRouteRLExperiment
from experiments.random_embeddings_rl_experiment import RandomEmbeddingsRLExperiment

ExperimentClass = type[Experiment]

EXPERIMENT_REGISTRY: dict[str, ExperimentClass] = {
    BaseRLExperiment.experiment_type: BaseRLExperiment,
    TimeSeriesEmbeddingRLExperiment.experiment_type: TimeSeriesEmbeddingRLExperiment,
    JointAutoencoderRLExperiment.experiment_type: JointAutoencoderRLExperiment,
    NGramRouteRLExperiment.experiment_type: NGramRouteRLExperiment,
    RandomEmbeddingsRLExperiment.experiment_type: RandomEmbeddingsRLExperiment,
}


def resolve_experiment(experiment_type: str) -> ExperimentClass:
    """Look up an experiment class by name or raise a descriptive error."""

    try:
        return EXPERIMENT_REGISTRY[experiment_type]
    except KeyError as error:
        available: str = ", ".join(sorted(EXPERIMENT_REGISTRY))
        raise ValueError(
            f"Unknown experiment type '{experiment_type}'. Available: {available}"
        ) from error
