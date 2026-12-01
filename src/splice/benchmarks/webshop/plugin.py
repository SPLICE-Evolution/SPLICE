from __future__ import annotations

from ...core.models import Split, TaskSpec
from ..base import JsonSplitBenchmark
from .query import (
    instruction_from_trajectory,
    normalize_instruction,
    validate_instruction,
)


class WebShop(JsonSplitBenchmark):
    name = "webshop"

    def public_action_vocabulary(self):
        return {
            "text": "One action per turn: search[query] or click[label], wrapped in <action>...</action>. Only click labels in the current page's admissible actions. search updates the results page; click can open an item, choose an option, navigate, or buy now. The provider matches the inner search/click action, excluding reasoning. No action can trigger a skill after the episode terminates.",
            "single_turn": False,
        }

    def normalize_item(
        self,
        raw: dict[str, object],
        *,
        split: Split,
    ) -> TaskSpec:
        task_id = str(
            raw.get("id") or raw.get("session_id") or raw.get("task_id") or ""
        ).strip()
        if not task_id:
            raise ValueError("WebShop task has no session identity")
        instruction = str(raw.get("instruction") or raw.get("goal") or "").strip()
        return TaskSpec(
            task_id=task_id,
            split=split,
            revision=str(raw.get("revision") or task_id),
            task_type=str(raw.get("task_type") or "shopping"),
            public_payload={
                **raw,
                "id": task_id,
                "session_id": str(raw.get("session_id") or task_id),
                "instruction": instruction,
            },
            private_payload={},
        )

    def public_task_for_evidence(self, task, result):
        instruction = instruction_from_trajectory(result.trajectory)
        provided = str(task.public_payload.get("instruction") or "")
        if provided.strip() and instruction:
            validate_instruction(provided, result.trajectory)
        return {
            **task.public_payload,
            "instruction": normalize_instruction(instruction or provided),
        }
