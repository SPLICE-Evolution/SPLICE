"""Repository-native SpreadsheetBench code-generation executor."""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from ...core.models import (
    AgentContext,
    EpisodeResult,
    MethodState,
    TaskSpec,
)
from ...runtime.inference import OpenAICompatibleClient
from ..execution import ContainerConfig
from ..workbook_agent import (
    WorkbookCodeAgent,
    run_generated_code,
    workbook_output_observation,
    write_trajectory,
)
from .evaluator import compare_workbooks


class SpreadsheetExecutor:
    def __init__(
        self,
        *,
        client: OpenAICompatibleClient,
        max_turns: int = 5,
        max_completion_tokens: int = 4_096,
        execution_timeout: int = 120,
        container: ContainerConfig | None = None,
    ) -> None:
        self.agent = WorkbookCodeAgent(
            client=client,
            max_turns=max_turns,
            max_output_tokens=max_completion_tokens,
            execution_timeout_seconds=execution_timeout,
            container=container,
        )
        self.execution_timeout = execution_timeout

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
        inputs = [Path(str(path)) for path in task.public_payload["input_workbooks"]]
        goldens = [Path(str(path)) for path in task.private_payload["golden_workbooks"]]
        if len(inputs) != len(goldens) or not inputs:
            raise ValueError(f"invalid workbook cases for {task.task_id}")
        local_inputs = []
        for index, input_path in enumerate(inputs):
            local_input = attempt_root / f"case-{index:03d}-input{input_path.suffix}"
            shutil.copy2(input_path, local_input)
            local_inputs.append(local_input)
        first_output = attempt_root / "case-000-output.xlsx"
        agent_result = self.agent.solve(
            instruction=str(task.public_payload["instruction"]),
            input_path=local_inputs[0],
            output_path=first_output,
            context=context,
            work_dir=attempt_root / "agent",
            seed=_attempt_seed(
                context.metadata.get("rollout_seed"),
                task_id=task.task_id,
                replicate_index=replicate_index,
            ),
        )
        trajectory = list(agent_result.trajectory)
        cases: list[dict[str, Any]] = []
        passed = 0
        evaluation_position = str(task.private_payload["evaluation_answer_position"])
        for index, (input_path, golden_path) in enumerate(
            zip(local_inputs, goldens, strict=True)
        ):
            output_path = attempt_root / f"case-{index:03d}-output.xlsx"
            if index == 0:
                execution_ok = agent_result.success
                execution_error = agent_result.error
            elif agent_result.code:
                execution_ok, execution_error = run_generated_code(
                    agent_result.code,
                    input_path=input_path,
                    output_path=output_path,
                    cwd=attempt_root / "agent",
                    timeout_seconds=self.execution_timeout,
                    container=self.agent.container,
                )
            else:
                execution_ok = False
                execution_error = "no solution code"
            evaluation_ok = False
            reason = execution_error
            if execution_ok:
                if index > 0:
                    trajectory.append(
                        workbook_output_observation(output_path, case_index=index)
                    )
                evaluation_ok, reason = compare_workbooks(
                    golden_path,
                    output_path,
                    evaluation_position,
                )
            if evaluation_ok:
                passed += 1
            cases.append(
                {
                    "case_index": index,
                    "execution_ok": execution_ok,
                    "passed": evaluation_ok,
                    "reason": reason,
                }
            )
        hard = float(passed == len(cases))
        soft = passed / len(cases)
        evaluation_ts_ms = time.time_ns() // 1_000_000
        write_trajectory(
            attempt_root / "conversation.json",
            tuple(trajectory),
        )
        result_payload = {
            "hard": hard,
            "soft": soft,
            "llm_ok": bool(agent_result.code),
            "n_pass": passed,
            "n_cases": len(cases),
            "n_turns": agent_result.turns,
            "cases": cases,
            "fail_reason": (
                ""
                if hard
                else next(
                    (str(case["reason"]) for case in cases if not case["passed"]),
                    agent_result.error,
                )
            ),
        }
        (attempt_root / "result.json").write_text(
            json.dumps(
                result_payload,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        artifacts = tuple(
            path.relative_to(output_dir).as_posix()
            for path in sorted(attempt_root.rglob("*"))
            if path.is_file()
        )
        result = EpisodeResult(
            attempt_id=attempt_id,
            task_id=task.task_id,
            split=task.split,
            step=step,
            replicate_index=replicate_index,
            hard=hard,
            soft=soft,
            valid_for_scoring=True,
            valid_for_learning=True,
            trajectory=tuple(trajectory),
            feedback={
                "fail_reason": result_payload["fail_reason"],
                "cases": cases,
                "n_pass": passed,
                "n_cases": len(cases),
            },
            artifact_refs=artifacts,
            metadata={
                "n_turns": agent_result.turns,
                "mode": "repository_native_codegen",
                "evaluation_ts_ms": evaluation_ts_ms,
            },
            agent_context={
                "input_contract": self.agent.input_contract(),
                "target_system_prompt": agent_result.system_prompt,
                "target_user_prompt": agent_result.user_prompt,
            },
            final_observable_action=agent_result.code,
        )
        from .plugin import _answer_diff

        return replace(
            result,
            protected_target_diff={
                "answer_diff": _answer_diff(
                    task,
                    result=result,
                    output_dir=output_dir,
                )
            },
        )


def _attempt_seed(
    rollout_seed: object,
    *,
    task_id: str,
    replicate_index: int,
) -> int | None:
    if isinstance(rollout_seed, bool) or not isinstance(rollout_seed, int):
        return None
    digest = hashlib.sha256(
        f"{rollout_seed}:{task_id}:{replicate_index}".encode()
    ).digest()
    return int.from_bytes(digest[:4], "big")
