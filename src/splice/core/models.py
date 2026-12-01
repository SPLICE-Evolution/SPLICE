"""Method-neutral runtime records."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from .context_provider import TurnContextProvider
from .context_tools import ContextTools


class Split(str, Enum):
    TRAIN = "train"
    SELECTION = "selection"
    TEST = "test"


@dataclass(frozen=True, slots=True)
class TaskSpec:
    task_id: str
    split: Split
    revision: str = "v1"
    task_type: str = "default"
    public_payload: dict[str, Any] = field(default_factory=dict)
    private_payload: dict[str, Any] = field(
        default_factory=dict,
        repr=False,
    )


@dataclass(frozen=True, slots=True)
class BatchSpec:
    batch_id: str
    split: Split
    task_ids: tuple[str, ...]
    seed: int
    replicate_count: int = 1


@dataclass(frozen=True, slots=True)
class ModelState:
    version: str
    checkpoint_ref: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class SkillState:
    version: str
    content: str = ""
    content_ref: str | None = None
    entries: tuple[dict[str, Any], ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class MethodState:
    method: str
    revision: int
    model: ModelState
    skill: SkillState | None = None
    optimizer: dict[str, Any] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: str = "splice.method-state.v1"


@dataclass(frozen=True, slots=True)
class AgentContext:
    system: str = ""
    skill: str = ""
    retrieval: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    tools: ContextTools | None = field(
        default=None, repr=False, compare=False, metadata={"serialize": False}
    )
    turn_provider: TurnContextProvider | None = field(
        default=None, repr=False, compare=False, metadata={"serialize": False}
    )


@dataclass(frozen=True, slots=True)
class EpisodeResult:
    attempt_id: str
    task_id: str
    split: Split
    step: int
    replicate_index: int
    hard: float
    soft: float
    valid_for_scoring: bool
    valid_for_learning: bool
    trajectory: tuple[dict[str, Any], ...] = ()
    feedback: dict[str, Any] | None = None
    artifact_refs: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)
    agent_context: dict[str, Any] = field(default_factory=dict)
    final_observable_action: Any = None
    protected_target_diff: Any = field(default=None, repr=False)
    schema_version: str = "splice.episode.v1"


@dataclass(frozen=True, slots=True, kw_only=True)
class EvidenceRecord:
    """Canonical evidence; adapters expose each method's upstream view."""

    attempt_id: str
    task_id: str
    task_type: str
    benchmark: str = "unknown"
    split: Split = Split.TRAIN
    step: int = 0
    replicate_index: int = 0
    public_task: dict[str, Any] = field(default_factory=dict)
    agent_context: dict[str, Any] = field(default_factory=dict)
    observable_trajectory: tuple[dict[str, Any], ...] = ()
    final_observable_action: Any = None
    execution_feedback: dict[str, Any] | None = None
    protected_target_diff: Any = field(default=None, repr=False)
    outcome: dict[str, Any] = field(default_factory=dict)
    method_trace: dict[str, Any] = field(default_factory=dict)
    artifact_refs: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: str = "splice.evidence.v1"

    @property
    def success(self) -> bool:
        return bool(self.outcome.get("success", False))

    @property
    def reward(self) -> float:
        return float(self.outcome.get("reward", 0.0))


@dataclass(frozen=True, slots=True)
class AggregateScore:
    hard: float
    soft: float
    task_count: int
    attempt_count: int
    task_scores: dict[str, dict[str, float]]


@dataclass(frozen=True, slots=True)
class UpdateResult:
    candidate: MethodState
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class CandidateGateResult:
    candidate: MethodState
    allow_commit: bool = True
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class StepResult:
    step: int
    parent: MethodState
    candidate: MethodState
    committed: MethodState
    train_score: AggregateScore
    parent_selection_score: AggregateScore | None
    candidate_selection_score: AggregateScore | None
    accepted: bool
    update_details: dict[str, Any] = field(default_factory=dict)
