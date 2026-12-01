"""LiveMathematicianBench v7 March-June benchmark adapter."""

from __future__ import annotations

from ...core.models import Split, TaskSpec
from ..base import JsonSplitBenchmark


class LiveMathematicianBench(JsonSplitBenchmark):
    name = "livemathematicianbench"

    def public_action_vocabulary(self):
        return {
            "text": "One actor completion solving the public multiple-choice math task and giving a boxed label from that task's choices. There are no subsequent actor actions. Skills must use general triggers; correct options and proof sketches are unavailable to the creator.",
            "single_turn": True,
        }

    def normalize_item(
        self,
        raw: dict[str, object],
        *,
        split: Split,
    ) -> TaskSpec:
        task_id = str(raw.get("id") or "").strip()
        question = str(raw.get("question") or "").strip()
        answer = str(raw.get("answer") or "").strip().upper()
        raw_choices = raw.get("choices")
        if (
            not isinstance(raw_choices, list)
            or len(raw_choices) < 2
            or any(not isinstance(choice, dict) for choice in raw_choices)
        ):
            raise ValueError(f"LiveMathematicianBench item has no choices: {task_id!r}")
        choices = [
            {
                "label": str(choice.get("label") or "").strip().upper(),
                "text": str(choice.get("text") or "").strip(),
            }
            for choice in raw_choices
        ]
        labels = {choice["label"] for choice in choices}
        if (
            not task_id
            or not question
            or answer not in labels
            or len(labels) != len(choices)
            or "" in labels
            or any(not choice["text"] for choice in choices)
        ):
            raise ValueError(f"incomplete LiveMathematicianBench item: {task_id!r}")
        theorem_types = _theorem_types(raw.get("theorem_type"))
        public = {
            "id": task_id,
            "month": str(raw.get("month") or ""),
            "no": int(raw.get("no") or 0),
            "paper_link": str(raw.get("paper_link") or ""),
            "question": question,
            "choices": choices,
            "theorem_type": theorem_types,
            "substitution_resistant": bool(raw.get("substitution_resistant", False)),
        }
        return TaskSpec(
            task_id=task_id,
            split=split,
            revision=str(raw.get("paper_link") or task_id),
            task_type="|".join(theorem_types),
            public_payload=public,
            private_payload={
                "answer": answer,
                "source_file": str(raw.get("source_file") or ""),
            },
        )


def _theorem_types(value: object) -> list[str]:
    if isinstance(value, list):
        result = [str(item).strip() for item in value if str(item).strip()]
    else:
        text = str(value or "").strip()
        result = [text] if text else []
    return result or ["unknown"]
