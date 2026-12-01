"""The protocol controls training phases; a session executes one update."""

from dataclasses import dataclass, field
from typing import Protocol

from .records import LivePolicy, PolicyCheckpoint, PolicyTrainingBatch


@dataclass(frozen=True, slots=True)
class TrainingResult:
    checkpoint: PolicyCheckpoint | LivePolicy
    metrics: dict[str, float] = field(default_factory=dict)


class TrainingSession(Protocol):
    def activate(self, checkpoint: PolicyCheckpoint) -> None: ...

    def train(
        self, *, update_id: str, parent: PolicyCheckpoint, batch: PolicyTrainingBatch
    ) -> TrainingResult: ...

    def close(self) -> None: ...

    def persist(self, policy: LivePolicy) -> PolicyCheckpoint: ...

    def snapshot(self, policy: LivePolicy) -> PolicyCheckpoint: ...

    def commit_snapshot(self, checkpoint: PolicyCheckpoint) -> None: ...

    def commit_checkpoint(
        self, checkpoint: PolicyCheckpoint, *, retention: str
    ) -> None: ...
