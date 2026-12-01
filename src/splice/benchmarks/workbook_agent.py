"""Shared repository-native workbook code-generation agent."""

from __future__ import annotations

import json
import re
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..core.context_tools import tool_feedback
from ..core.models import AgentContext
from ..runtime.inference import OpenAICompatibleClient
from ..runtime.inference.context import complete_with_context
from .execution import ContainerConfig, require_output_file, run_container

WORKBOOK_INSTRUCTIONS = """\
You are a Python programmer performing spreadsheet tasks.

Write one self-contained program that reads the workbook at INPUT_PATH, applies the user's instruction, and saves the result to OUTPUT_PATH. Preserve workbook content not covered by the instruction.

Use the Python standard library, openpyxl, or pandas. Do not print anything, request interactive input, or hardcode file paths.

Return only the complete program in a single fenced Python code block."""


@dataclass(frozen=True, slots=True)
class WorkbookAgentResult:
    code: str
    trajectory: tuple[dict[str, Any], ...]
    turns: int
    success: bool
    error: str = ""
    system_prompt: str = ""
    user_prompt: str = ""


class WorkbookCodeAgent:
    def __init__(
        self,
        *,
        client: OpenAICompatibleClient,
        max_turns: int = 5,
        max_output_tokens: int = 16_384,
        execution_timeout_seconds: int = 600,
        container: ContainerConfig | None = None,
    ) -> None:
        self.client = client
        self.container = container or ContainerConfig()
        self.max_turns = max_turns
        self.max_output_tokens = max_output_tokens
        self.execution_timeout_seconds = execution_timeout_seconds

    def input_contract(self) -> dict[str, Any]:
        return {
            "instructions": WORKBOOK_INSTRUCTIONS,
            "tools": ["python"],
            "max_turns": self.max_turns,
            "max_output_tokens_per_model_call": self.max_output_tokens,
            "execution_timeout_seconds": self.execution_timeout_seconds,
        }

    def solve(
        self,
        *,
        instruction: str,
        input_path: Path,
        output_path: Path,
        context: AgentContext,
        work_dir: Path,
        seed: int | None = None,
    ) -> WorkbookAgentResult:
        work_dir.mkdir(parents=True, exist_ok=True)
        system = "\n\n".join(
            part
            for part in (
                WORKBOOK_INSTRUCTIONS,
                context.system,
                context.skill,
                context.retrieval,
            )
            if part.strip()
        )
        user = (
            f"# Instruction\n{instruction.strip()}\n\n"
            "# Input workbook preview (BEFORE execution)\n"
            "The preview may be incomplete.\n"
            f"{preview_workbook(input_path)}\n\n"
            "# File interface\n"
            "INPUT_PATH and OUTPUT_PATH are provided as Python globals, "
            "environment variables, and command-line arguments "
            "sys.argv[1] and sys.argv[2]."
        )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        trajectory: list[dict[str, Any]] = [
            {
                "role": "user",
                "content": user,
                "ts": _epoch_ms(),
            }
        ]
        last_code = ""
        last_error = ""
        for turn in range(1, self.max_turns + 1):
            result = complete_with_context(
                self.client,
                context=context,
                messages=messages,
                max_output_tokens=self.max_output_tokens,
                seed=(seed + turn - 1 if seed is not None else None),
            )
            raw = result.content
            code = extract_python(raw)
            last_code = code
            (work_dir / "solution.py").write_text(
                code + "\n",
                encoding="utf-8",
            )
            execution_started_at_ms = _epoch_ms()
            ok, execution = run_generated_code(
                code,
                input_path=input_path,
                output_path=output_path,
                cwd=work_dir,
                timeout_seconds=self.execution_timeout_seconds,
                container=self.container,
            )
            execution_ended_at_ms = _epoch_ms()
            if result.finish_reason == "length":
                execution = (
                    "The model response reached its output token limit "
                    f"({self.max_output_tokens} tokens) and may be incomplete. "
                    "Complete Python code blocks are supported; an unfinished "
                    "code fence is not evidence that code fences are invalid.\n"
                    + execution
                )
            trajectory.append(
                {
                    "type": "assistant",
                    "turn": turn,
                    "content": raw,
                    "finish_reason": result.finish_reason,
                    "ts": execution_started_at_ms,
                }
            )
            trajectory.append(
                {
                    "type": "tool_call",
                    "name": "python",
                    "input": {"code": code},
                    "tool_call_id": f"workbook-python-{turn}",
                    "turn": turn,
                    "ok": ok,
                    "output": execution,
                    **({"error_code": "execution_failed"} if not ok else {}),
                    "started_at_ms": execution_started_at_ms,
                    "ended_at_ms": execution_ended_at_ms,
                }
            )
            if ok:
                trajectory.append(workbook_output_observation(output_path))
                return WorkbookAgentResult(
                    code=code,
                    trajectory=tuple(trajectory),
                    turns=turn,
                    success=True,
                    system_prompt=system,
                    user_prompt=user,
                )
            last_error = execution
            guidance = tool_feedback(
                context, name="python", output=execution, failed=True, step=turn
            )
            retry_prompt = (
                "The program failed in the harness. Return a "
                "complete corrected Python program.\n\n"
                f"Execution feedback:\n{execution[:12_000]}"
            )
            if guidance:
                retry_prompt += "\n\n" + guidance
            if turn < self.max_turns:
                messages.extend(
                    [
                        {"role": "assistant", "content": raw},
                        {
                            "role": "user",
                            "content": retry_prompt,
                        },
                    ]
                )
                trajectory.append(
                    {
                        "role": "user",
                        "turn": turn + 1,
                        "content": retry_prompt,
                        "ts": _epoch_ms(),
                    }
                )
        return WorkbookAgentResult(
            code=last_code,
            trajectory=tuple(trajectory),
            turns=self.max_turns,
            success=False,
            error=last_error or "no executable program produced",
            system_prompt=system,
            user_prompt=user,
        )


def preview_workbook(
    path: Path,
    *,
    data_only: bool = False,
    max_rows: int = 30,
    max_columns: int = 16,
) -> str:
    import openpyxl

    workbook = openpyxl.load_workbook(
        path,
        data_only=data_only,
        read_only=True,
    )
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.formula import ArrayFormula, DataTableFormula

    chunks = []
    try:
        for sheet in workbook.worksheets:
            if sheet.max_row is None or sheet.max_column is None:
                try:
                    sheet.calculate_dimension(force=True)
                except (UnboundLocalError, ValueError):
                    # openpyxl cannot infer dimensions for a completely
                    # empty read-only worksheet with no dimension record.
                    pass
            row_count = int(sheet.max_row or 0)
            column_count = int(sheet.max_column or 0)
            chunks.append(
                f"## {sheet.title} ({row_count} rows x {column_count} columns)"
            )
            if row_count < 1 or column_count < 1:
                chunks.append("")
                continue
            for row_number, row in enumerate(
                sheet.iter_rows(
                    min_row=1,
                    max_row=min(row_count, max_rows),
                    max_col=min(column_count, max_columns),
                    values_only=False,
                ),
                start=1,
            ):
                rendered = []
                for column_number, cell in enumerate(row, start=1):
                    raw = cell.value
                    if isinstance(raw, ArrayFormula):
                        value = f"[array ref={raw.ref}] {raw.text or ''}"
                    elif isinstance(raw, DataTableFormula):
                        value = (
                            "[dataTable "
                            + " ".join(
                                f"{key}={value}" for key, value in raw if key != "t"
                            )
                            + "]"
                        )
                    else:
                        value = "" if raw is None else str(raw)
                    if len(value) > 80:
                        value = value[:77] + "..."
                    coordinate = f"{get_column_letter(column_number)}{row_number}"
                    rendered.append(f"{coordinate}={value}")
                chunks.append(" | ".join(rendered))
            if row_count > max_rows:
                chunks.append(f"... {row_count - max_rows} additional rows")
            chunks.append("")
    finally:
        workbook.close()
    return "\n".join(chunks)[:48_000]


def workbook_output_observation(path: Path, *, case_index: int = 0) -> dict[str, Any]:
    """Observe the generated artifact without consulting private answer regions."""
    try:
        preview = (
            "## Stored values and formula text\n"
            + preview_workbook(path)
            + "\n\n## Cached values (data_only=True, no recalculation)\n"
            + preview_workbook(path, data_only=True)
        )
    except Exception as exc:  # noqa: BLE001
        # Generated files can be malformed despite a successful Python exit.
        # Record that observation; the evaluator still scores the original file.
        preview = f"Output workbook preview unavailable: {type(exc).__name__}: {exc}"
    return {
        "type": "observation",
        "role": "user",
        "content": (
            f"# Generated output workbook (AFTER execution, case {case_index})\n"
            "This is the program's actual output, not a reference answer. "
            "Both previews are bounded; omitted cells were not observed here.\n\n"
            + preview
        ),
        "ts": _epoch_ms(),
    }


def extract_python(text: str) -> str:
    match = re.search(
        r"```(?:python|py)?\s*\n(.*?)```",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    return (match.group(1) if match else text).strip()


def run_generated_code(
    code: str,
    *,
    input_path: Path,
    output_path: Path,
    cwd: Path,
    timeout_seconds: int,
    container: ContainerConfig | None = None,
) -> tuple[bool, str]:
    """Execute the proposed program in a restricted container, never on the host."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() or output_path.is_symlink():
        if output_path.is_dir() and not output_path.is_symlink():
            raise ValueError("workbook output path is a directory")
        output_path.unlink()
    cwd.mkdir(parents=True, exist_ok=True)
    script = (
        'INPUT_PATH = "/input/workbook.xlsx"\n'
        'OUTPUT_PATH = "/output/workbook.xlsx"\n' + code + "\n"
    )
    # Each invocation has its own files, including repeated cases and repairs.
    with tempfile.TemporaryDirectory(prefix="execution-", dir=cwd) as temporary:
        work = Path(temporary)
        runner = work / "run_solution.py"
        runner.write_text(script, encoding="utf-8")
        destination = work / "output"
        destination.mkdir()
        completed = run_container(
            config=container or ContainerConfig(),
            command=[
                "python",
                "-I",
                "/input/run_solution.py",
                "/input/workbook.xlsx",
                "/output/workbook.xlsx",
            ],
            inputs={
                "/input/run_solution.py": runner,
                "/input/workbook.xlsx": input_path,
            },
            output_dir=destination,
            output_files=["workbook.xlsx"],
            timeout_seconds=timeout_seconds,
            environment={
                "INPUT_PATH": "/input/workbook.xlsx",
                "OUTPUT_PATH": "/output/workbook.xlsx",
            },
        )
        if completed.returncode:
            return (
                False,
                f"exit code {completed.returncode}\n{completed.stdout}".strip(),
            )
        generated = destination / "workbook.xlsx"
        try:
            require_output_file(generated)
            import openpyxl

            workbook = openpyxl.load_workbook(
                generated, read_only=True, data_only=False
            )
            workbook.close()
        except Exception as exc:  # noqa: BLE001
            return False, f"OUTPUT_PATH is not a readable xlsx workbook: {exc}"
        shutil.copyfile(generated, output_path)
    return True, completed.stdout.strip()


def write_trajectory(path: Path, rows: tuple[dict[str, Any], ...]) -> None:
    path.write_text(
        json.dumps(rows, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _epoch_ms() -> int:
    return time.time_ns() // 1_000_000
