"""Repository-native inference with the pinned official LCB evaluator."""

from __future__ import annotations

import base64
import io
import json
import pickle
import re
import tempfile
import time
import zlib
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
from ..execution import ContainerConfig, require_output_file, run_container

_CODE_FENCE = re.compile(
    r"```(?:python|py)?\s*\n(?P<code>.*?)```",
    flags=re.IGNORECASE | re.DOTALL,
)


def extract_python_code(content: str) -> str:
    matches = list(_CODE_FENCE.finditer(content))
    if matches:
        return matches[-1].group("code").strip()
    return content.strip()


CODE_INSTRUCTIONS = (
    "You are an expert Python competitive programmer. "
    "Solve the problem correctly and return the complete "
    "Python solution in one fenced ```python code block. "
    "The program must follow the requested stdin/stdout or "
    "starter-code interface and pass all hidden tests."
)


class LiveCodeBenchExecutor:
    def __init__(
        self,
        *,
        data_root: str | Path,
        evaluator_root: str | Path,
        client: OpenAICompatibleClient,
        max_completion_tokens: int = 32_768,
        test_timeout_seconds: int = 6,
        evaluator_timeout_seconds: int = 900,
        container: ContainerConfig | None = None,
    ) -> None:
        self.container = container or ContainerConfig()
        self.data_root = Path(data_root).expanduser().resolve()
        self.evaluator_root = Path(evaluator_root).expanduser().resolve()
        self.client = client
        self.max_completion_tokens = max_completion_tokens
        self.test_timeout_seconds = test_timeout_seconds
        self.evaluator_timeout_seconds = evaluator_timeout_seconds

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
        problem = self._load_problem(task)
        system = "\n\n".join(
            part
            for part in (
                CODE_INSTRUCTIONS,
                context.system,
                context.skill,
                context.retrieval,
            )
            if part.strip()
        )
        user = self._user_prompt(task.public_payload)
        turn_started_at_ms = _epoch_ms()
        response = complete_with_context(
            self.client,
            context=context,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            max_output_tokens=self.max_completion_tokens,
        )
        turn_ended_at_ms = _epoch_ms()
        code = extract_python_code(response.content)
        code_submission = {"source": "final_response"}
        (attempt_root / "model_output.txt").write_text(
            response.content,
            encoding="utf-8",
        )
        (attempt_root / "solution.py").write_text(
            code + ("\n" if code and not code.endswith("\n") else ""),
            encoding="utf-8",
        )
        evaluation = self._evaluate(problem, code)
        evaluation_ts_ms = _epoch_ms()
        worker_error = str(evaluation.get("worker_error") or "").strip()
        trajectory = self._trajectory(
            user=user,
            response=response,
            code=code,
            turn_started_at_ms=turn_started_at_ms,
            turn_ended_at_ms=turn_ended_at_ms,
        )
        trajectory += (_public_sample_observation(problem, evaluation),)
        artifacts = (
            str(attempt_root / "model_output.txt"),
            str(attempt_root / "solution.py"),
        )
        if worker_error:
            return EpisodeResult(
                attempt_id=attempt_id,
                task_id=task.task_id,
                split=task.split,
                step=step,
                replicate_index=replicate_index,
                hard=0.0,
                soft=0.0,
                valid_for_scoring=False,
                valid_for_learning=False,
                trajectory=trajectory,
                feedback={"evaluator_error": worker_error},
                artifact_refs=artifacts,
                metadata={
                    "subset": task.public_payload.get("subset"),
                    "evaluator_error": worker_error,
                    "evaluation_ts_ms": evaluation_ts_ms,
                    "code_submission": code_submission,
                },
                agent_context={
                    "input_contract": {
                        "instructions": CODE_INSTRUCTIONS,
                        "max_turns": 1,
                        "max_output_tokens_per_model_call": self.max_completion_tokens,
                    },
                    "target_system_prompt": system,
                    "target_user_prompt": user,
                },
                final_observable_action=code,
            )
        raw_results = evaluation.get("results")
        results = raw_results if isinstance(raw_results, list) else []
        passed = sum(_test_passed(value) for value in results)
        total = self._test_count(problem)
        hard = float(total > 0 and passed == total)
        soft = passed / total if total else 0.0
        metadata = (
            evaluation.get("metadata")
            if isinstance(evaluation.get("metadata"), dict)
            else {}
        )
        feedback = {
            "tests_passed": passed,
            "tests_total": total,
            "error_code": metadata.get("error_code"),
            "error_message": metadata.get("error_message"),
        }
        return EpisodeResult(
            attempt_id=attempt_id,
            task_id=task.task_id,
            split=task.split,
            step=step,
            replicate_index=replicate_index,
            hard=hard,
            soft=soft,
            valid_for_scoring=True,
            valid_for_learning=True,
            trajectory=trajectory,
            feedback=feedback,
            artifact_refs=artifacts,
            metadata={
                "subset": task.public_payload.get("subset"),
                "platform": task.public_payload.get("platform"),
                "difficulty": task.public_payload.get("difficulty"),
                "tests_passed": passed,
                "tests_total": total,
                "finish_reason": response.finish_reason,
                "input_tokens": response.input_tokens,
                "output_tokens": response.output_tokens,
                "evaluator": "LiveCodeBench official testing_util.py",
                "evaluation_ts_ms": evaluation_ts_ms,
                "code_submission": code_submission,
            },
            agent_context={
                "input_contract": {
                    "instructions": CODE_INSTRUCTIONS,
                    "max_turns": 1,
                    "max_output_tokens_per_model_call": self.max_completion_tokens,
                },
                "target_system_prompt": system,
                "target_user_prompt": user,
            },
            final_observable_action=code,
            protected_target_diff={
                "tests_passed": [_test_passed(value) for value in results],
                "passed_count": passed,
                "total_count": total,
            },
        )

    def _load_problem(self, task: TaskSpec) -> dict[str, Any]:
        relative = Path(str(task.private_payload["problem_file"]))
        path = (self.data_root / relative).resolve()
        if path != self.data_root and self.data_root not in path.parents:
            raise ValueError(f"LiveCodeBench problem escapes data root: {relative}")
        if not path.is_file():
            raise FileNotFoundError(path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        if str(payload.get("question_id") or "") != task.task_id:
            raise ValueError(f"LiveCodeBench problem identity mismatch: {path}")
        return dict(payload)

    def _evaluate(
        self,
        problem: dict[str, Any],
        code: str,
    ) -> dict[str, Any]:
        tests = _test_cases(problem)
        sample = {
            "input_output": json.dumps(
                {
                    "inputs": [row["input"] for row in tests],
                    "outputs": [row["output"] for row in tests],
                    "fn_name": _metadata(problem).get("func_name"),
                },
                ensure_ascii=False,
            )
        }
        with tempfile.TemporaryDirectory(prefix="splice-lcb-evaluator-") as work:
            root = Path(work)
            output = root / "output"
            output.mkdir()
            request = root / "request.json"
            request.write_text(
                json.dumps(
                    {
                        "sample": sample,
                        "code": code,
                        "timeout_seconds": self.test_timeout_seconds,
                    }
                ),
                encoding="utf-8",
            )
            evaluator = (
                self.evaluator_root / "lcb_runner" / "evaluation" / "testing_util.py"
            )
            completed = run_container(
                config=self.container,
                command=[
                    "python",
                    "-I",
                    "/input/evaluator_worker.py",
                    "--evaluator-file",
                    "/input/testing_util.py",
                    "--payload-file",
                    "/input/request.json",
                    "--result-file",
                    "/output/result.json",
                ],
                inputs={
                    "/input/evaluator_worker.py": Path(__file__).with_name(
                        "evaluator_worker.py"
                    ),
                    "/input/testing_util.py": evaluator,
                    "/input/request.json": request,
                },
                output_dir=output,
                output_files=["result.json"],
                timeout_seconds=self.evaluator_timeout_seconds,
            )
            result_path = output / "result.json"
            try:
                require_output_file(result_path, max_bytes=4 * 1024 * 1024)
                payload = json.loads(result_path.read_text(encoding="utf-8"))
                if not isinstance(payload, dict):
                    raise ValueError("evaluator result is not an object")
            except (OSError, ValueError) as exc:
                return {
                    "worker_error": (
                        f"official evaluator result unavailable ({type(exc).__name__}, "
                        f"exit {completed.returncode}): {completed.stdout[-1000:]}"
                    )
                }
        if completed.returncode != 0 and "worker_error" not in payload:
            payload["worker_error"] = (
                f"official evaluator exited {completed.returncode}: {completed.stdout[-1000:]}"
            )
        return dict(payload)

    @staticmethod
    def _user_prompt(public: dict[str, Any]) -> str:
        prompt = f"### Problem\n{public['question_content']}\n\n"
        starter = str(public.get("starter_code") or "").strip()
        if starter:
            prompt += (
                "Use this starter code and preserve its callable interface:\n"
                f"```python\n{starter}\n```\n"
            )
        else:
            prompt += (
                "Read input from stdin and write the answer to stdout. "
                "Do not hard-code sample cases.\n"
            )
        return prompt

    @staticmethod
    def _trajectory(
        *,
        user: str,
        response: Any,
        code: str,
        turn_started_at_ms: int,
        turn_ended_at_ms: int,
    ) -> tuple[dict[str, Any], ...]:
        return (
            {
                "role": "user",
                "content": user,
                "ts": turn_started_at_ms,
            },
            {
                "role": "assistant",
                "content": response.content,
                "reasoning_content": response.reasoning_content,
                "finish_reason": response.finish_reason,
                "ts": turn_ended_at_ms,
            },
            {"type": "extracted_solution", "code": code},
        )

    @staticmethod
    def _test_count(problem: dict[str, Any]) -> int:
        return len(_test_cases(problem))


class _DataOnlyUnpickler(pickle.Unpickler):
    """Upstream encodes a JSON string in pickle; no globals are needed."""

    def find_class(self, module: str, name: str) -> Any:
        raise ValueError("LiveCodeBench encoded data must not reference Python globals")


def _decode_json_field(value: object) -> Any:
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        decoded = base64.b64decode(value.encode("utf-8"))
        return json.loads(
            _DataOnlyUnpickler(io.BytesIO(zlib.decompress(decoded))).load()
        )


def _test_cases(problem: dict[str, Any]) -> list[dict[str, Any]]:
    public = _decode_json_field(problem.get("public_test_cases") or "[]")
    private = _decode_json_field(problem.get("private_test_cases") or "[]")
    if not isinstance(public, list) or not isinstance(private, list):
        raise ValueError("LiveCodeBench test cases must be JSON arrays")
    return [dict(row) for row in [*public, *private] if isinstance(row, dict)]


def _public_sample_observation(problem: dict[str, Any], evaluation: dict[str, Any]):
    """Project the public prefix of actual evaluator results after submission."""
    public = _decode_json_field(problem.get("public_test_cases") or "[]")
    if not isinstance(public, list):
        raise ValueError("LiveCodeBench public tests must be an array")
    results = evaluation.get("results", [])
    if not isinstance(results, list) or evaluation.get("worker_error"):
        results = []
    samples = []
    for index, sample in enumerate(public):
        observed = index < len(results)
        samples.append(
            {
                "sample_index": index,
                "input": sample["input"],
                "expected_output": sample["output"],
                "status": ("passed" if _test_passed(results[index]) else "failed")
                if observed
                else "not_observed",
                "evaluation_result": results[index] if observed else None,
            }
        )
    return {
        "type": "observation",
        "role": "user",
        "content": (
            "# Public-sample evaluation AFTER submission\n"
            "These are results from actual execution. The evaluator stops early "
            "on failure; not_observed samples were not established as passing. "
            "No hidden tests are included. No further actor turn was performed.\n"
            + json.dumps({"public_samples": samples}, ensure_ascii=False)
        ),
        "ts": _epoch_ms(),
    }


def _metadata(problem: dict[str, Any]) -> dict[str, Any]:
    value = _decode_json_field(problem.get("metadata") or "{}")
    return dict(value) if isinstance(value, dict) else {}


def _test_passed(value: object) -> bool:
    return value is True or (isinstance(value, (int, float)) and value > 0)


def _epoch_ms() -> int:
    return time.time_ns() // 1_000_000
