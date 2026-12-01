"""LiveCodeBench combined v5+v6 benchmark adapter."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

from ...core.models import EpisodeResult, EvidenceRecord, Split, TaskSpec
from ..base import JsonSplitBenchmark

_EXPERIENCE_CODE_CHARS = 12_000


class LiveCodeBench(JsonSplitBenchmark):
    name = "livecodebench"

    def public_action_vocabulary(self):
        return {
            "text": "One actor completion containing the requested executable solution code. There is no follow-up actor action and no public hidden-test feedback during the episode. Skills must use general triggers.",
            "single_turn": True,
        }

    def normalize_item(
        self,
        raw: dict[str, object],
        *,
        split: Split,
    ) -> TaskSpec:
        task_id = str(
            raw.get("question_id") or raw.get("id") or raw.get("task_id") or ""
        ).strip()
        question = str(raw.get("question_content") or "").strip()
        problem_file = str(raw.get("problem_file") or "").strip()
        if not task_id or not question or not problem_file:
            raise ValueError(f"incomplete LiveCodeBench item: {task_id!r}")
        relative = Path(problem_file)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"unsafe LiveCodeBench problem path: {problem_file}")
        public = {key: value for key, value in raw.items() if key != "problem_file"}
        public.update(
            {
                "id": task_id,
                "question_id": task_id,
                "question_content": question,
            }
        )
        subset = str(raw.get("subset") or "unknown")
        return TaskSpec(
            task_id=task_id,
            split=split,
            revision=(f"{subset}:{str(raw.get('contest_date') or task_id)}"),
            task_type=(
                f"{str(raw.get('platform') or 'unknown')}:"
                f"{str(raw.get('difficulty') or 'unknown')}"
            ),
            public_payload=public,
            private_payload={"problem_file": problem_file},
        )

    def project_evidence(
        self,
        result: EpisodeResult,
    ) -> EvidenceRecord:
        code = _extracted_solution(result.trajectory)
        visible_conversation = tuple(
            {key: value for key, value in row.items() if key != "reasoning_content"}
            for row in result.trajectory
            if row.get("role") in {"user", "assistant"}
        )
        compact_trajectory = (
            *visible_conversation,
            {
                "type": "solution",
                **_bounded_code(code),
            },
            {
                "type": "evaluation",
                "tests_passed": result.metadata.get("tests_passed"),
                "tests_total": result.metadata.get("tests_total"),
                "error_code": ((result.feedback or {}).get("error_code")),
                "error_message": ((result.feedback or {}).get("error_message")),
            },
        )
        evidence = super().project_evidence(result)
        return replace(
            evidence,
            observable_trajectory=compact_trajectory,
            metadata={
                key: result.metadata.get(key)
                for key in (
                    "subset",
                    "platform",
                    "difficulty",
                    "tests_passed",
                    "tests_total",
                    "finish_reason",
                    "output_tokens",
                    "evaluator_error",
                    "evaluation_ts_ms",
                )
                if result.metadata.get(key) is not None
            },
        )


def _extracted_solution(
    trajectory: tuple[dict[str, Any], ...],
) -> str:
    for row in reversed(trajectory):
        if row.get("type") == "extracted_solution":
            return str(row.get("code") or "")
    return ""


def _bounded_code(code: str) -> dict[str, Any]:
    if len(code) <= _EXPERIENCE_CODE_CHARS:
        return {"code": code, "truncated": False}
    half = _EXPERIENCE_CODE_CHARS // 2
    return {
        "code": code[:half] + code[-half:],
        "truncated": True,
        "original_chars": len(code),
    }
