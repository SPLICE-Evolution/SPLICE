"""Evolution method contract."""

from __future__ import annotations

from abc import ABC, abstractmethod

from ..core.models import (
    AgentContext,
    EvidenceRecord,
    MethodState,
    ModelState,
    TaskSpec,
    UpdateResult,
)


class Method(ABC):
    name: str
    supports_update: bool = True

    @abstractmethod
    def initialize(self, model: ModelState) -> MethodState:
        raise NotImplementedError

    @abstractmethod
    def prepare_context(
        self,
        task: TaskSpec,
        state: MethodState,
    ) -> AgentContext:
        raise NotImplementedError

    @abstractmethod
    def update(
        self,
        *,
        parent: MethodState,
        experiences: list[EvidenceRecord],
        step: int,
    ) -> UpdateResult:
        raise NotImplementedError
