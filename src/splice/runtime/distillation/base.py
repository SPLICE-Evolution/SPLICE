"""Skill-distillation client contracts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Protocol, Sequence

Validator = Callable[[dict[str, Any]], Sequence[str]]


@dataclass(frozen=True, slots=True)
class MethodEvidence:
    """One adapter-produced optimizer input record."""

    attempt_id: str
    adapter: str
    payload: dict[str, Any]
    schema_version: str = "splice.method-evidence.v1"


class DistillationClient(Protocol):
    """Structured skill-distillation operation."""

    def complete(
        self,
        *,
        system: str,
        payload: dict[str, Any],
        validator: Validator | None = None,
        max_output_tokens: int | None = None,
        output_schema: dict[str, Any] | None = None,
        evidence: Sequence[MethodEvidence] | None = None,
        stage: str | None = None,
    ) -> dict[str, Any]: ...
