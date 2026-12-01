"""Explicit attempt identities shared by protocols, executors, and capture."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Iterator

from .models import AgentContext, Split


@dataclass(frozen=True, slots=True)
class RolloutSpec:
    attempt_id: str
    task_id: str
    group_id: str
    replicate_index: int
    seed: int
    policy_version: str
    skill_version: str | None
    context: AgentContext


@dataclass(frozen=True, slots=True)
class RolloutPlan:
    batch_id: str
    split: Split
    step: int
    attempts: tuple[RolloutSpec, ...]

    def __post_init__(self):
        ids = [attempt.attempt_id for attempt in self.attempts]
        if not ids or len(ids) != len(set(ids)):
            raise ValueError("rollout plans require distinct nonempty attempts")
        if len({attempt.policy_version for attempt in self.attempts}) != 1:
            raise ValueError("a frozen batch must use one policy version")


@dataclass(slots=True)
class AttemptExecution:
    attempt: RolloutSpec
    model_call_refs: list[str] = field(default_factory=list)


_CURRENT_ATTEMPT: ContextVar[AttemptExecution | None] = ContextVar(
    "splice_attempt", default=None
)


@contextmanager
def attempt_scope(attempt: RolloutSpec) -> Iterator[AttemptExecution]:
    execution = AttemptExecution(attempt)
    token = _CURRENT_ATTEMPT.set(execution)
    try:
        yield execution
    finally:
        _CURRENT_ATTEMPT.reset(token)


def current_attempt() -> RolloutSpec:
    execution = _CURRENT_ATTEMPT.get()
    if execution is None:
        raise RuntimeError(
            "trainable generation requires a protocol-owned attempt scope"
        )
    return execution.attempt


def record_model_call(reference: str) -> None:
    execution = _CURRENT_ATTEMPT.get()
    if execution is None:
        raise RuntimeError("model capture requires an active attempt")
    execution.model_call_refs.append(reference)


def model_call_count() -> int:
    execution = _CURRENT_ATTEMPT.get()
    if execution is None:
        raise RuntimeError("model call count requires an active attempt")
    return len(execution.model_call_refs)
