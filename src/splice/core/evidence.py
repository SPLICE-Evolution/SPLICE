"""Canonical evidence projection helpers."""

from __future__ import annotations

from typing import Any

_PROTECTED_KEYS = frozenset(
    {
        "answer",
        "answers",
        "expected",
        "gold",
        "golden",
        "ground_truth",
        "reference",
        "reference_text",
        "test_patch",
    }
)


def observable_feedback(
    feedback: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Remove target/reference fields from ordinary execution feedback."""

    if feedback is None:
        return None
    return {
        key: value
        for key, value in feedback.items()
        if key.casefold() not in _PROTECTED_KEYS
    }


def protected_target(
    private_payload: dict[str, Any],
    *,
    final_action: Any,
) -> dict[str, Any] | None:
    targets = {
        key: value
        for key, value in private_payload.items()
        if key.casefold() in _PROTECTED_KEYS
    }
    if not targets:
        return None
    return {
        "prediction": final_action,
        "target": targets,
    }


def infer_final_action(
    trajectory: tuple[dict[str, Any], ...],
    feedback: dict[str, Any] | None,
) -> Any:
    if feedback:
        for key in (
            "predicted_answer",
            "prediction",
            "answer",
            "final_action",
        ):
            if feedback.get(key) not in (None, ""):
                return feedback[key]
    for row in reversed(trajectory):
        for key in ("code", "action", "content"):
            value = row.get(key)
            if value not in (None, ""):
                return value
    return None
