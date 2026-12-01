"""Exact generation records and complete on-policy training batches."""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import Any


@dataclass(frozen=True, slots=True)
class TurnTrace:
    prompt_ids: tuple[int, ...]
    output_ids: tuple[int, ...]
    output_logprobs: tuple[float, ...]
    loss_mask: tuple[int, ...]
    policy_version: str
    tokenizer_revision: str
    finish_reason: str
    rendered_prompt: str
    generated_text: str

    def __post_init__(self):
        size = len(self.output_ids)
        if not self.prompt_ids or not size:
            raise ValueError(
                "training turns require the actual prompt and generated token IDs"
            )
        if len(self.output_logprobs) != size or len(self.loss_mask) != size:
            raise ValueError(
                "generated tokens, logprobs, and loss mask must align exactly"
            )
        if any(value not in (0, 1) for value in self.loss_mask) or not any(
            self.loss_mask
        ):
            raise ValueError(
                "training turns require a binary nonempty action loss mask"
            )
        if not all(math.isfinite(value) for value in self.output_logprobs):
            raise ValueError("old-policy logprobs must be finite")

    @classmethod
    def from_mapping(cls, value: dict[str, Any]):
        _fields(value, cls)
        return cls(
            **{
                **value,
                **{
                    key: tuple(value[key])
                    for key in (
                        "prompt_ids",
                        "output_ids",
                        "output_logprobs",
                        "loss_mask",
                    )
                },
            }
        )


@dataclass(frozen=True, slots=True)
class PolicyRollout:
    attempt_id: str
    task_id: str
    group_id: str
    replicate_index: int
    policy_version: str
    skill_version: str | None
    reward: float
    success: bool
    turns: tuple[TurnTrace, ...]

    def __post_init__(self):
        if not math.isfinite(self.reward) or not self.turns:
            raise ValueError(
                "training rollouts require a finite reward and exact turn capture"
            )
        if any(turn.policy_version != self.policy_version for turn in self.turns):
            raise ValueError("rollout contains tokens from a different policy version")
        if self.replicate_index < 0:
            raise ValueError("replicate index cannot be negative")

    @classmethod
    def from_mapping(cls, value: dict[str, Any]):
        _fields(value, cls)
        return cls(
            **{
                **value,
                "turns": tuple(TurnTrace.from_mapping(row) for row in value["turns"]),
            }
        )


@dataclass(frozen=True, slots=True)
class PolicyTrainingBatch:
    batch_id: str
    policy_version: str
    group_size: int
    rollouts: tuple[PolicyRollout, ...]

    def __post_init__(self):
        if self.group_size < 2 or not self.rollouts:
            raise ValueError("GRPO requires nonempty groups with at least two rollouts")
        ids = [row.attempt_id for row in self.rollouts]
        if len(ids) != len(set(ids)):
            raise ValueError("training batch has duplicate attempts")
        for group in self.groups().values():
            if len(group) != self.group_size:
                raise ValueError("training batch has an incomplete GRPO group")
            if len({row.task_id for row in group}) != 1:
                raise ValueError("one GRPO group must contain one task")
            if {row.replicate_index for row in group} != set(range(self.group_size)):
                raise ValueError("GRPO group must contain every distinct replicate")
            if any(row.policy_version != self.policy_version for row in group):
                raise ValueError("GRPO batch must use one frozen policy")

    def groups(self) -> dict[str, tuple[PolicyRollout, ...]]:
        groups: dict[str, list[PolicyRollout]] = {}
        for row in self.rollouts:
            groups.setdefault(row.group_id, []).append(row)
        return {key: tuple(rows) for key, rows in groups.items()}

    @classmethod
    def from_mapping(cls, value: dict[str, Any]):
        _fields(value, cls)
        return cls(
            **{
                **value,
                "rollouts": tuple(
                    PolicyRollout.from_mapping(row) for row in value["rollouts"]
                ),
            }
        )


@dataclass(frozen=True, slots=True)
class PolicyCheckpoint:
    policy_version: str
    base_model_id: str
    inference_path: str
    training_path: str
    reference_path: str
    optimizer_step: int
    backend_revision: str

    def __post_init__(self):
        if not all(
            (
                self.policy_version,
                self.base_model_id,
                self.inference_path,
                self.training_path,
                self.reference_path,
                self.backend_revision,
            )
        ):
            raise ValueError(
                "policy checkpoints require inference, training, reference, and backend provenance"
            )
        if self.optimizer_step < 0:
            raise ValueError("optimizer step cannot be negative")

    @classmethod
    def from_mapping(cls, value: dict[str, Any]):
        _fields(value, cls)
        return cls(**value)


@dataclass(frozen=True, slots=True)
class LivePolicy:
    """Weights owned by a live trainer; this record is not a disk checkpoint."""

    policy_version: str
    base_model_id: str
    reference_path: str
    optimizer_step: int
    backend_revision: str
    session_id: str

    def __post_init__(self):
        if (
            not all(
                (
                    self.policy_version,
                    self.base_model_id,
                    self.reference_path,
                    self.backend_revision,
                    self.session_id,
                )
            )
            or self.optimizer_step < 1
        ):
            raise ValueError(
                "live policies require their owning session and optimizer step"
            )

    @classmethod
    def from_mapping(cls, value):
        _fields(value, cls)
        return cls(**value)


def policy_from_mapping(value):
    cls = LivePolicy if "session_id" in value else PolicyCheckpoint
    return cls.from_mapping(value)


def _fields(value, cls):
    if not isinstance(value, dict) or set(value) != {
        field.name for field in fields(cls)
    }:
        raise ValueError(f"expected current {cls.__name__} fields")
