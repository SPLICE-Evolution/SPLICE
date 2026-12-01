"""Stable JSON conversion without content-addressed identities."""

from __future__ import annotations

from dataclasses import fields, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from .models import (
    AggregateScore,
    EpisodeResult,
    MethodState,
    ModelState,
    SkillState,
    Split,
    StepResult,
)


def to_primitive(value: Any) -> Any:
    if is_dataclass(value):
        return {
            f.name: to_primitive(getattr(value, f.name))
            for f in fields(value)
            if f.metadata.get("serialize", True)
        }
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, dict):
        return {str(key): to_primitive(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_primitive(item) for item in value]
    return value


def method_state_from_dict(raw: dict[str, Any]) -> MethodState:
    _current_record(raw, MethodState, "splice.method-state.v1")
    _current_record(raw["model"], ModelState)
    payload = dict(raw)
    payload["model"] = ModelState(**raw["model"])
    if raw["skill"] is not None:
        _current_record(raw["skill"], SkillState)
        payload["skill"] = SkillState(
            **{**raw["skill"], "entries": tuple(raw["skill"]["entries"])}
        )
    return MethodState(**payload)


def episode_result_from_dict(raw: dict[str, Any]) -> EpisodeResult:
    _current_record(raw, EpisodeResult, "splice.episode.v1")
    return EpisodeResult(
        **{
            **raw,
            "split": Split(raw["split"]),
            "trajectory": tuple(raw["trajectory"]),
            "artifact_refs": tuple(raw["artifact_refs"]),
        }
    )


def step_result_from_dict(raw: dict[str, Any]) -> StepResult:
    _current_record(raw, StepResult)
    payload = dict(raw)
    for name in ("parent", "candidate", "committed"):
        payload[name] = method_state_from_dict(raw[name])
    for name in ("train_score", "parent_selection_score", "candidate_selection_score"):
        if raw[name] is not None:
            _current_record(raw[name], AggregateScore)
            payload[name] = AggregateScore(**raw[name])
    return StepResult(**payload)


def _current_record(raw: Any, cls: type, schema: str | None = None) -> None:
    """Check storage boundaries once; never repair historical records."""
    if not isinstance(raw, dict) or set(raw) != {f.name for f in fields(cls)}:
        raise ValueError(
            f"expected current {cls.__name__} fields; replay old artifacts with their original Git revision"
        )
    if schema is not None and raw["schema_version"] != schema:
        raise ValueError(
            f"unsupported {cls.__name__} schema: {raw['schema_version']!r}"
        )
