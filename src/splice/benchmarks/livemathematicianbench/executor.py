"""Repository-native LiveMathematicianBench MCQ evaluator."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ...core.models import (
    AgentContext,
    EpisodeResult,
    MethodState,
    TaskSpec,
)
from ...runtime.inference import OpenAICompatibleClient
from ...runtime.inference.context import complete_with_context

_BOXED_ANSWER = re.compile(r"\\boxed\s*\{([^{}]*)\}")
_ANSWER_PHRASE = re.compile(
    r"\b(?P<final>final\s+)?answer\b"
    r"(?:(?P<copula>\s+is\b)|(?P<separator>\s*[:=]))?"
    r"\s*[:=]?\s*\(?\s*",
    flags=re.IGNORECASE,
)


def extract_answer(content: str, labels: Sequence[str]) -> str | None:
    """Extract an actual choice label; explicit invalid final answers stay invalid."""
    text = str(content or "").strip()
    allowed = {label.upper() for label in labels}
    if not allowed:
        return None
    boxed = list(_BOXED_ANSWER.finditer(text))
    if boxed:
        answer = boxed[-1].group(1).strip().upper()
        return answer if answer in allowed else None
    if text.upper() in allowed:
        return text.upper()
    alternatives = "|".join(
        re.escape(label) for label in sorted(allowed, key=len, reverse=True)
    )
    phrases = list(_ANSWER_PHRASE.finditer(text))
    for phrase in reversed(phrases):
        match = re.match(
            rf"({alternatives})(?=$|[\s).,;:!?])",
            text[phrase.end() :],
            flags=re.IGNORECASE,
        )
        answer = match.group(1).upper() if match else None
        if answer in allowed:
            return answer
        if any(phrase.group(key) for key in ("final", "copula", "separator")):
            return None
        # A bare noun such as "this answer follows" is not a new declaration.
    standalone = list(re.finditer(rf"(?<!\w)({alternatives})(?!\w)", text))
    return standalone[-1].group(1) if standalone else None


def math_instructions(labels: Sequence[str]) -> str:
    options = (
        " or ".join(labels)
        if len(labels) == 2
        else ", ".join(labels[:-1]) + ", or " + labels[-1]
    )
    return (
        "You are an expert mathematician. Answer the "
        "multiple-choice question accurately. Think carefully "
        "and put the final answer in the format "
        "\\boxed{X}, where X is " + options + "."
    )


class LiveMathematicianBenchExecutor:
    def __init__(
        self,
        *,
        client: OpenAICompatibleClient,
        max_completion_tokens: int = 16_384,
    ) -> None:
        if max_completion_tokens < 1:
            raise ValueError("max_completion_tokens must be positive")
        self.client = client
        self.max_completion_tokens = max_completion_tokens

    def execute(
        self,
        *,
        benchmark: str,
        task: TaskSpec,
        context: AgentContext,
        state: MethodState,
        step: int,
        replicate_index: int,
        attempt_id: str,
        output_dir: Path,
    ) -> EpisodeResult:
        del benchmark, state
        attempt_root = output_dir / attempt_id
        attempt_root.mkdir(parents=True, exist_ok=True)
        labels = [choice["label"] for choice in task.public_payload["choices"]]
        instructions = math_instructions(labels)
        system = "\n\n".join(
            part
            for part in (
                instructions,
                context.system,
                context.skill,
                context.retrieval,
            )
            if part.strip()
        )
        user = _user_prompt(task.public_payload)
        started_at_ms = _epoch_ms()
        response = complete_with_context(
            self.client,
            context=context,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            max_output_tokens=self.max_completion_tokens,
        )
        ended_at_ms = _epoch_ms()
        prediction = extract_answer(response.content, labels)
        expected = str(task.private_payload["answer"]).upper()
        correct = prediction == expected
        (attempt_root / "model_output.txt").write_text(
            response.content,
            encoding="utf-8",
        )
        (attempt_root / "response.json").write_text(
            json.dumps(
                {
                    "content": response.content,
                    "reasoning_content": response.reasoning_content,
                    "finish_reason": response.finish_reason,
                    "input_tokens": response.input_tokens,
                    "output_tokens": response.output_tokens,
                },
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        trajectory = (
            {
                "role": "user",
                "content": user,
                "ts": started_at_ms,
            },
            {
                "role": "assistant",
                "content": response.content,
                "reasoning_content": response.reasoning_content,
                "finish_reason": response.finish_reason,
                "ts": ended_at_ms,
            },
            {
                "type": "evaluation",
                "predicted_answer": prediction,
                "correct": correct,
            },
        )
        score = float(correct)
        return EpisodeResult(
            attempt_id=attempt_id,
            task_id=task.task_id,
            split=task.split,
            step=step,
            replicate_index=replicate_index,
            hard=score,
            soft=score,
            valid_for_scoring=True,
            valid_for_learning=True,
            trajectory=trajectory,
            feedback={
                "predicted_answer": prediction,
                "correct_answer": expected,
                "parse_success": prediction is not None,
            },
            artifact_refs=(
                str(attempt_root / "model_output.txt"),
                str(attempt_root / "response.json"),
            ),
            metadata={
                "month": task.public_payload.get("month"),
                "theorem_type": task.public_payload.get("theorem_type"),
                "substitution_resistant": task.public_payload.get(
                    "substitution_resistant"
                ),
                "predicted_answer": prediction,
                "parse_success": prediction is not None,
                "finish_reason": response.finish_reason,
                "input_tokens": response.input_tokens,
                "output_tokens": response.output_tokens,
                "evaluation_ts_ms": _epoch_ms(),
            },
            agent_context={
                "input_contract": {
                    "instructions": instructions,
                    "max_turns": 1,
                    "max_output_tokens_per_model_call": self.max_completion_tokens,
                },
                "target_system_prompt": system,
                "target_user_prompt": user,
            },
            final_observable_action=prediction or response.content,
            protected_target_diff={
                "correct_answer": expected,
                "predicted_answer": prediction,
            },
        )


def _user_prompt(public: dict[str, Any]) -> str:
    lines = [
        "Answer the following multiple-choice question.",
        "",
        "Question:",
        str(public["question"]),
        "",
        "Choices:",
    ]
    for choice in public["choices"]:
        lines.append(f"{choice['label']}. {choice['text']}")
    lines.extend(("", "Your answer:"))
    return "\n".join(lines)


def _epoch_ms() -> int:
    return time.time_ns() // 1_000_000
