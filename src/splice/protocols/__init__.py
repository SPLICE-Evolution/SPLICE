"""SPLICE evolution, synchronous training, asynchronous training and evaluation."""

from .splice_async_training import SpliceAsyncTraining, SpliceAsyncTrainingConfig
from .splice_contrastive_training import (
    SpliceContrastiveTraining,
    SpliceContrastiveTrainingConfig,
)
from .splice_joint_evolution import SpliceJointEvolution, SpliceJointEvolutionConfig
from .static_eval import StaticEvaluation

PROTOCOL_CONFIGS = {
    "splice_joint_evolution": SpliceJointEvolutionConfig,
    "splice_contrastive_training": SpliceContrastiveTrainingConfig,
    "splice_async_training": SpliceAsyncTrainingConfig,
}

__all__ = [
    "SpliceJointEvolution",
    "SpliceJointEvolutionConfig",
    "SpliceContrastiveTraining",
    "SpliceContrastiveTrainingConfig",
    "SpliceAsyncTraining",
    "SpliceAsyncTrainingConfig",
    "StaticEvaluation",
    "PROTOCOL_CONFIGS",
]
