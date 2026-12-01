import re
from pathlib import Path
from typing import Any

from ...core.models import EpisodeResult, Split, TaskSpec
from ..base import JsonSplitBenchmark
from .evaluator import (
    generate_cell_names,
    normalize_cell_range,
    qualified_answer_ranges,
)


class SpreadsheetBench(JsonSplitBenchmark):
    name = "spreadsheetbench"

    def public_action_vocabulary(self):
        return {
            "text": "One action is a complete Python program that reads the provided input workbook and writes the requested output workbook. The harness executes it and returns public execution feedback; only execution failures lead to another actor turn. Triggers match the previous full assistant program response, including code fences. Match broad code patterns; no knowledge of protected cells or gold workbooks is available.",
            "single_turn": False,
        }

    private_keys = JsonSplitBenchmark.private_keys | {
        "answer_position",
        "answer_sheet",
        "evaluation_answer_position",
    }

    def normalize_item(
        self,
        raw: dict[str, object],
        *,
        split: Split,
    ) -> TaskSpec:
        task_id = str(raw.get("id") or "").strip()
        instruction = str(raw.get("instruction") or "").strip()
        answer_position = str(raw.get("answer_position") or "").strip()
        if not task_id or not instruction or not answer_position:
            raise ValueError(f"incomplete SpreadsheetBench item: {task_id!r}")
        if self.data_root is None:
            raise ValueError("SpreadsheetBench requires data_root")
        relative = str(raw.get("spreadsheet_path") or f"spreadsheet/{task_id}")
        task_dir = Path(relative)
        if not task_dir.is_absolute():
            task_dir = self.data_root / task_dir
        task_dir = task_dir.resolve()
        if not task_dir.is_dir():
            raise FileNotFoundError(task_dir)
        cases = _discover_cases(task_dir)
        if not cases:
            raise ValueError(f"SpreadsheetBench task has no cases: {task_id}")
        answer_sheet = str(raw.get("answer_sheet") or "").strip()
        evaluation_position = _evaluation_position(
            answer_position,
            answer_sheet,
            cases[0][1],
        )
        public = {
            key: value for key, value in raw.items() if key not in self.private_keys
        }
        public.update(
            {
                "id": task_id,
                "instruction": instruction,
                "spreadsheet_path": relative,
                "task_dir": task_dir.as_posix(),
                "input_workbooks": [input_path.as_posix() for input_path, _ in cases],
            }
        )
        private = {
            "answer_position": answer_position,
            "answer_sheet": answer_sheet,
            "evaluation_answer_position": evaluation_position,
            "golden_workbooks": [golden.as_posix() for _, golden in cases],
        }
        instruction_type = str(raw.get("instruction_type") or "")
        task_type = (
            "cell_level"
            if "cell" in instruction_type.casefold()
            else ("sheet_level" if "sheet" in instruction_type.casefold() else "other")
        )
        return TaskSpec(
            task_id=task_id,
            split=split,
            revision=str(raw.get("revision") or task_id),
            task_type=task_type,
            public_payload=public,
            private_payload=private,
        )


def _discover_cases(task_dir: Path) -> list[tuple[Path, Path]]:
    cases = []
    for suffixes in (
        ("_input.xlsx", "_answer.xlsx"),
        ("_init.xlsx", "_golden.xlsx"),
    ):
        for input_path in sorted(task_dir.glob(f"*{suffixes[0]}")):
            golden = input_path.with_name(
                input_path.name.replace(suffixes[0], suffixes[1])
            )
            if golden.is_file():
                cases.append((input_path, golden))
    if not cases:
        initial = task_dir / "initial.xlsx"
        golden = task_dir / "golden.xlsx"
        if initial.is_file() and golden.is_file():
            cases.append((initial, golden))
    return cases


def _evaluation_position(
    answer_position: str,
    answer_sheet: str,
    golden_path: Path,
) -> str:
    if not answer_sheet or "!" in answer_position:
        return answer_position
    import openpyxl

    workbook = openpyxl.load_workbook(
        golden_path,
        data_only=True,
        read_only=True,
    )
    try:
        if answer_sheet in workbook.sheetnames or not workbook.sheetnames:
            return f"{answer_sheet}!{answer_position}"
        return answer_position
    finally:
        workbook.close()


def _answer_diff(
    task: TaskSpec,
    *,
    result: EpisodeResult,
    output_dir: Path,
    max_cells: int = 32,
) -> list[dict[str, Any]]:
    import openpyxl

    output_by_case = {}
    for ref in result.artifact_refs:
        match = re.search(r"case-(\d+)-output\.xlsx$", ref)
        if match:
            output_by_case[int(match.group(1))] = output_dir / ref
    records = []
    answer_position = str(task.private_payload["evaluation_answer_position"])
    for case_index, golden_raw in enumerate(task.private_payload["golden_workbooks"]):
        golden_path = Path(str(golden_raw))
        output_path = output_by_case.get(case_index)
        if output_path is None or not output_path.is_file():
            records.append(
                {
                    "case_index": case_index,
                    "output_available": False,
                }
            )
            continue
        try:
            golden = openpyxl.load_workbook(
                golden_path,
                data_only=True,
            )
            predicted = openpyxl.load_workbook(
                output_path,
                data_only=True,
            )
        except Exception as exc:  # noqa: BLE001
            records.append(
                {
                    "case_index": case_index,
                    "output_available": True,
                    "load_error": str(exc)[:500],
                }
            )
            continue
        mismatches = []
        checked = 0
        try:
            for sheet_name, cell_range in qualified_answer_ranges(
                answer_position,
                list(golden.sheetnames),
            ):
                if sheet_name not in predicted.sheetnames:
                    mismatches.append(
                        {
                            "sheet": sheet_name,
                            "issue": "missing_output_sheet",
                        }
                    )
                    continue
                normalized = normalize_cell_range(
                    cell_range,
                    max_row=max(1, golden[sheet_name].max_row),
                )
                for coordinate in generate_cell_names(normalized):
                    checked += 1
                    expected = golden[sheet_name][coordinate].value
                    actual = predicted[sheet_name][coordinate].value
                    if expected != actual and len(mismatches) < max_cells:
                        mismatches.append(
                            {
                                "sheet": sheet_name,
                                "cell": coordinate,
                                "expected": _bounded_value(expected),
                                "actual": _bounded_value(actual),
                            }
                        )
        finally:
            golden.close()
            predicted.close()
        records.append(
            {
                "case_index": case_index,
                "output_available": True,
                "checked_cells": checked,
                "mismatches": mismatches,
                "mismatch_list_truncated": len(mismatches) >= max_cells,
            }
        )
    return records


def _bounded_value(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return str(value)[:500]
